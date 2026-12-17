#!/usr/bin/env ruby
# Compare identical teacher-forced token prefixes on the production HTTP ordinary graph.
# Candidate logits (not full vocabulary) are read from the ordinary head.
require 'optparse'
require 'digest'
require 'json'
require_relative 'ordinary_schedule'
module OrdinaryBatchAudit
  module_function
  def candidates(bytes)
    raise ArgumentError, 'expected nonempty packed id/logit pairs' if bytes.empty? || bytes.bytesize%8!=0
    rows=bytes.unpack('L<e'*(bytes.bytesize/8)).each_slice(2).to_a
    raise ArgumentError,'nonfinite candidate' unless rows.all? { |_,logit| logit.finite? }
    raise ArgumentError,'duplicate candidate ID' unless rows.map(&:first).uniq.size==rows.size
    rows.sort_by { |id,logit| [-logit,id] }
  end
  def compare(a,b)
    x,y=candidates(a),candidates(b)
    left,right=x.to_h,y.to_h
    common=left.keys & right.keys
    {same_bytes:a==b,top1_equal:x.first.first==y.first.first,top1:[x.first.first,y.first.first],
     margins:[x,y].map { |rows| rows.size>1 ? rows[0][1]-rows[1][1] : nil },
     overlap:common.size,max_common_logit_delta:common.map { |id| (left.fetch(id)-right.fetch(id)).abs }.max}
  end
end
if $PROGRAM_NAME==__FILE__
  experimental = false
  gpu=nil
  capacity=32768
  lengths=[24,33,34,4097,4098]
  schedule='production'
  parser=OptionParser.new do |o|
    o.on('--experimental',
        'Allow experimental diagnostic kernel configurations') do
      experimental = true
    end
    o.on('--schedule MODE', OrdinarySchedule::MODES) { |v| schedule=v }
    o.banner="Usage: ruby diagnostics/check-ordinary-batch.rb [--experimental] [--schedule MODE] [--gpu INDEX] [--context-size N] [--lengths LIST] MODEL.gguf TOKENS.bin"
    o.on('--gpu INDEX',Integer) { |n| gpu=n }
    o.on('--context-size N',Integer) { |n| capacity=n }
    o.on('--lengths LIST',Array) { |v| lengths=v.map { |n| Integer(n,10) }.uniq }
  end
  parser.parse!
  abort parser.to_s unless ARGV.size==2 && gpu && gpu>=0 && capacity.between?(1,65536) &&
    !lengths.empty? && lengths.all? { |n| n.between?(2,capacity) }
  # The release policy is a CLI contract: enforce it before loading the model
  # or any native backend, so rejections are fast and testable without a build.
  require_relative '../lib/citron/release_policy'
  Citron::ReleasePolicy.configure!(context:capacity,batch:nil,draft:nil,looped:nil,langfix:false,
    experimental:experimental,host:nil,allow_remote:false)
  require_relative '../lib/citron/generation'
  require_relative '../lib/citron/sampling'
  model=Citron::GGUF.new(ARGV[0])
  Citron::Generation.validate_model(model,capacity)
  bytes=File.binread(ARGV[1])
  abort 'invalid token file' if bytes.empty? || bytes.bytesize%4!=0
  ids=bytes.unpack('l<*')
  vocab=Citron::Vocab.open(ARGV[0])
  begin
    size=model.tensors.fetch('output.weight').dims.last
    abort 'invalid token ID' unless ids.all? { |id| id.between?(0,size-1) }
  ensure
    Citron::Vocab.close(vocab)
  end
  sampling=Citron::Sampling.new(reasoning:'off',temperature:0,presence_penalty:0,repetition_penalty:1)
  failures=0
  lengths.each do |length|
    sequence=ids.cycle.take(length)
    outputs={}
    [1,32,4096].each do |batch|
      lifetime=Citron::Compute::Lifetime.new
      begin
        Citron::Qwen4Verifier.open(model,capacity,gpu_index:gpu,batch:batch,prompt_tokens:OrdinarySchedule.prompt_tokens(schedule,length-1),
          candidates:20,sampling:sampling,ordinary:true,device_features:true,split_ffn:false,lifetime:lifetime) do |target|
          widths=Hash.new(0)
          target.prefill(sequence[0...-1]) { |_,width| widths[width]+=1 }
          row=target.step(sequence.last)
          abort 'position or history mismatch' unless target.position==length && target.tokens==sequence
          abort 'requested full batch was not dispatched' if length-1>=batch && widths[batch].zero?
          abort 'expected 20 candidates' unless row.bytesize==160
          OrdinaryBatchAudit.candidates(row)
          outputs[batch]=row
          puts JSON.generate(event:'batch_probe',schedule:schedule,length:length,batch:batch,dispatch_widths:widths,
            fixture_sha256:Digest::SHA256.hexdigest(sequence.pack('l<*')),cyclic_extension:length>ids.size)
        end
      ensure
        lifetime.close
      end
    end
    [32,4096].each do |batch|
      result=OrdinaryBatchAudit.compare(outputs.fetch(1),outputs.fetch(batch))
      failures+=1 unless result[:top1_equal]
      puts JSON.generate(event:'comparison',schedule:schedule,length:length,batch:batch,**result)
    end
  end
  abort "#{failures} scalar/batch top-1 mismatches; investigate without relaxing thresholds" unless failures.zero?
  puts 'Selected candidate top-1 checks passed; byte differences, CPU reference, diverse fixtures and full production validation remain separate.'
end
