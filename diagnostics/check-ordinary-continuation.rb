#!/usr/bin/env ruby
# Compare a fixed isolated-CPU greedy reference continuation to production heads.
# Strict mode requires exactly the requested token count without EOG. Natural
# mode verifies identical tokens and identical termination (count or EOG position).
require 'json'
require 'open3'
require 'optparse'
require_relative 'ordinary_schedule'

module OrdinaryContinuation
  SUMMARY_PREFIX = 'reference-greedy summary: '.freeze
  MODES = %w[strict natural].freeze

  module_function

  def validate_options(requested, mode)
    raise ArgumentError, 'requested count must be between 1 and 256' unless requested.is_a?(Integer) && requested.between?(1,256)
    raise ArgumentError, 'mode must be strict or natural' unless MODES.include?(mode)
  end

  def reference_summary(stderr, requested:, mode:)
    validate_options(requested, mode)
    line = stderr.lines.reverse.find { |entry| entry.start_with?(SUMMARY_PREFIX) }
    raise ArgumentError, 'reference summary missing' unless line
    begin
      data = JSON.parse(line.delete_prefix(SUMMARY_PREFIX))
    rescue JSON::ParserError
      raise ArgumentError, 'reference summary invalid JSON'
    end
    raise ArgumentError, 'reference summary must be a JSON object' unless data.is_a?(Hash)
    raise ArgumentError, 'reference summary requested mismatch' unless data['requested'] == requested
    raise ArgumentError, 'reference summary mode mismatch' unless data['mode'] == mode
    raise ArgumentError, 'reference summary emitted invalid' unless data['emitted'].is_a?(Integer) && data['emitted'].between?(0,requested)
    termination = data['termination']
    raise ArgumentError, 'reference summary termination invalid' unless %w[count eog error].include?(termination)
    if termination == 'count'
      raise ArgumentError, 'reference count termination requires requested tokens' unless data['emitted'] == requested
    elsif termination == 'eog'
      raise ArgumentError, 'reference EOG termination must occur before requested count' unless data['emitted'] < requested
    end
    data
  end

  def parse_tokens(stdout, emitted)
    lines = stdout.lines
    raise ArgumentError, "reference emitted #{lines.size} token lines, expected #{emitted}" unless lines.size == emitted
    lines.map do |line|
      text = line.chomp
      raise ArgumentError, "invalid reference token line: #{text.inspect}" unless /\A[0-9]+\z/.match?(text)
      Integer(text,10)
    end
  end

  def compare(reference:, production:, requested:, mode:)
    validate_options(requested, mode)
    ref_ids = reference.fetch('ids')
    prod_ids = production.fetch('ids')
    ref_emitted = reference.fetch('emitted')
    prod_emitted = production.fetch('emitted')
    ref_termination = reference.fetch('termination')
    prod_termination = production.fetch('termination')
    reason = nil
    if mode == 'strict'
      unless ref_termination == 'count' && ref_emitted == requested && ref_ids.size == requested
        reason = 'reference did not emit the full strict continuation'
      end
      if reason.nil? && !(prod_termination == 'count' && prod_emitted == requested && prod_ids.size == requested)
        reason = 'production did not emit the full strict continuation'
      end
    end
    reason ||= 'emitted token count differs' unless ref_emitted == prod_emitted && ref_ids.size == ref_emitted && prod_ids.size == prod_emitted
    reason ||= 'termination differs' unless ref_termination == prod_termination
    reason ||= 'emitted tokens differ' unless ref_ids == prod_ids
    {requested: requested, mode: mode, reference_emitted: ref_emitted,
     reference_termination: ref_termination, emitted: prod_emitted,
     termination: prod_termination, parity: reason.nil?, error: reason}
  end
end

if $PROGRAM_NAME == __FILE__
  experimental = false
  schedule = 'production'
  parser = OptionParser.new do |o|
    o.banner = "usage: #{$0} [--experimental] [--schedule MODE] MODEL TOKENS REFERENCE_GREEDY GPU REQUESTED MODE"
    o.on('--experimental',
         'Allow experimental diagnostic kernel configurations') do
      experimental = true
    end
    o.on('--schedule MODE', OrdinarySchedule::MODES) { |v| schedule = v }
  end
  parser.parse!
  abort parser.to_s unless ARGV.size == 6
  model_path, tokens_path, reference_exe, gpu_arg, requested_arg, mode = ARGV
  begin
    gpu = Integer(gpu_arg,10)
    requested = Integer(requested_arg,10)
    abort 'GPU index must be nonnegative' if gpu.negative?
    OrdinaryContinuation.validate_options(requested,mode)
  rescue ArgumentError => error
    abort error.message
  end

  # The release policy is a CLI contract: enforce it before loading the model
  # or any native backend, so rejections are fast and testable without a build.
  require_relative '../lib/citron/release_policy'
  capacity = 32768
  Citron::ReleasePolicy.configure!(context: capacity, batch: nil, draft: nil, looped: nil,
    langfix: false, experimental: experimental, host: nil, allow_remote: false)

  require_relative '../lib/citron/generation'
  require_relative '../lib/citron/sampling'

  model = Citron::GGUF.new(model_path)
  bytes = File.binread(tokens_path)
  abort 'invalid token stream' if bytes.empty? || bytes.bytesize % 4 != 0
  ids = bytes.unpack('l<*')
  # Prefill needs at least one token; a single-token stream has no valid
  # prefill and empty-prefill support is not established for these diagnostics.
  abort 'token stream needs at least 2 tokens (prefill requires one token)' if ids.size < 2
  Citron::Generation.validate_model(model, capacity)
  vocab_size = model.tensors.fetch('output.weight').dims.last
  abort 'invalid token ID' unless ids.all? { |id| id.between?(0,vocab_size-1) }

  reference_stdout, reference_stderr, reference_status = Open3.capture3(
    {'CITRON_REFERENCE_VULKAN'=>nil}, reference_exe, model_path, tokens_path,
    capacity.to_s, requested.to_s, mode)
  begin
    summary = OrdinaryContinuation.reference_summary(reference_stderr,requested:requested,mode:mode)
    reference_ids = OrdinaryContinuation.parse_tokens(reference_stdout,summary.fetch('emitted'))
  rescue ArgumentError => error
    abort "invalid reference output: #{error.message}"
  end
  if mode == 'strict' && (summary['termination'] != 'count' || summary['emitted'] != requested)
    abort "strict continuation rejected reference termination=#{summary['termination']} emitted=#{summary['emitted']}"
  end
  abort 'reference-greedy failed' unless reference_status.success?
  abort 'invalid reference token ID' unless reference_ids.all? { |id| id.between?(0,vocab_size-1) }
  reference = {'ids'=>reference_ids,'emitted'=>summary.fetch('emitted'),'termination'=>summary.fetch('termination')}

  vocab = Citron::Vocab.open(model_path)
  sampling = Citron::Sampling.new(reasoning: 'off', temperature: 0, presence_penalty: 0, repetition_penalty: 1)
  failed = false
  begin
    [1, 32, 4096].each do |batch|
      lifetime = Citron::Compute::Lifetime.new
      begin
        Citron::Qwen4Verifier.open(model, capacity, gpu_index: gpu, batch: batch,
          prompt_tokens: OrdinarySchedule.prompt_tokens(schedule, ids.size - 1), candidates: 1, sampling: sampling, ordinary: true,
          device_features: true, split_ffn: false, lifetime: lifetime) do |target|
          widths = Hash.new(0)
          target.prefill(ids[0...-1]) { |_, width| widths[width] += 1 }
          token = ids.last
          actual = []
          termination = 'error'
          requested.times do
            token, logit = target.step(token).unpack('L<e')
            abort 'invalid production candidate' unless token && token < vocab_size && logit&.finite?
            if Citron::Vocab.eog?(vocab, token)
              termination = 'eog'
              break
            end
            actual << token
            if actual.size == requested
              termination = 'count'
              break
            end
          end
          production = {'ids'=>actual,'emitted'=>actual.size,'termination'=>termination}
          result = OrdinaryContinuation.compare(reference:reference,production:production,requested:requested,mode:mode)
          result[:schedule] = schedule
          result[:batch] = batch
          result[:dispatch_widths] = widths
          failed ||= !result[:parity]
          puts JSON.generate(result)
        end
      ensure
        lifetime.close
      end
    end
  ensure
    Citron::Vocab.close(vocab)
  end
  abort "CPU reference and production greedy continuation differ (#{mode} mode)" if failed
end
