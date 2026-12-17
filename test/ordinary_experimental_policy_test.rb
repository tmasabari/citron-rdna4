# Release-policy integration for the ordinary diagnostics' experimental opt-in.
# Verifies the real ReleasePolicy contract and that both diagnostic CLIs enforce
# it end to end: the scalar-compatible DeltaNet selection is rejected without
# the opt-in flag, accepted with it, and the default path is untouched. The
# policy check runs before any native/model load, so no GPU or model is needed.
require 'minitest/autorun'
require 'open3'
require_relative '../lib/citron/release_policy'

ROOT = File.expand_path('..', __dir__)

class OrdinaryExperimentalPolicyTest < Minitest::Test
  def configure(env, experimental:, batch: nil)
    Citron::ReleasePolicy.configure!(context: 32_768, batch: batch, draft: nil, looped: nil,
      langfix: false, experimental: experimental, host: nil, allow_remote: false, env: env)
  end

  def test_baseline_configuration_is_accepted
    assert_equal 4096, configure({}, experimental: false)
  end

  def test_baseline_env_value_is_accepted
    assert_equal 4096, configure({'CITRON_RDNA4_PREFILL_DELTA' => 'default'}, experimental: false)
  end

  def test_scalar_kernel_without_experimental_is_rejected
    error = assert_raises(ArgumentError) do
      configure({'CITRON_RDNA4_PREFILL_DELTA' => 'scalar'}, experimental: false)
    end
    assert_match(/requires --experimental/, error.message)
  end

  def test_scalar_kernel_with_experimental_is_accepted
    assert_nil configure({'CITRON_RDNA4_PREFILL_DELTA' => 'scalar'}, experimental: true)
  end

  def test_diagnostic_help_exposes_experimental_opt_in
    %w[check-ordinary-batch check-ordinary-continuation].each do |script|
      stdout, stderr, _status = Open3.capture3('ruby', "diagnostics/#{script}.rb", '--help', chdir: ROOT)
      assert_includes stdout + stderr, '--experimental'
    end
  end

  # CLI integration: the diagnostic process enforces the real policy through
  # ReleasePolicy.configure!. A nil value removes an inherited environment
  # variable so the host shell cannot mask or fake a rejection.

  def clean_env
    env = {}
    (Citron::ReleasePolicy::SAFE_ENV.keys + Citron::ReleasePolicy::EXPERIMENTAL_ENV).each do |key|
      env[key] = nil
    end
    %w[CITRON_HOST_STAGING CITRON_VRAM_GUARD_MIB CITRON_VRAM_RESERVE_MIB].each do |key|
      env[key] = nil
    end
    env
  end

  def run_cli(script, args, overrides)
    Open3.capture3(clean_env.merge(overrides), 'ruby', "diagnostics/#{script}.rb", *args, chdir: ROOT)
  end

  def test_batch_cli_rejects_scalar_kernel_without_opt_in
    _stdout, stderr, status = run_cli('check-ordinary-batch',
      ['--gpu', '0', '--context-size', '32768', '--lengths', '24', 'missing.gguf', 'missing.bin'],
      {'CITRON_RDNA4_PREFILL_DELTA' => 'scalar'})
    refute_predicate status, :success?
    assert_match(/CITRON_RDNA4_PREFILL_DELTA requires --experimental/, stderr)
  end

  def test_batch_cli_accepts_scalar_kernel_with_opt_in
    _stdout, stderr, status = run_cli('check-ordinary-batch',
      ['--experimental', '--gpu', '0', '--context-size', '32768', '--lengths', '24', 'missing.gguf', 'missing.bin'],
      {'CITRON_RDNA4_PREFILL_DELTA' => 'scalar'})
    refute_predicate status, :success?
    refute_match(/requires --experimental/, stderr)
    assert_match(/citron_native|missing\.gguf/, stderr)
  end

  def test_batch_cli_default_path_is_not_rejected
    _stdout, stderr, _status = run_cli('check-ordinary-batch',
      ['--gpu', '0', '--context-size', '32768', '--lengths', '24', 'missing.gguf', 'missing.bin'], {})
    refute_match(/requires --experimental/, stderr)
  end

  def test_continuation_cli_rejects_scalar_kernel_without_opt_in
    _stdout, stderr, status = run_cli('check-ordinary-continuation',
      ['missing.gguf', 'missing.bin', 'missing-reference', '0', '1', 'strict'],
      {'CITRON_RDNA4_PREFILL_DELTA' => 'scalar'})
    refute_predicate status, :success?
    assert_match(/CITRON_RDNA4_PREFILL_DELTA requires --experimental/, stderr)
  end

  def test_continuation_cli_accepts_scalar_kernel_with_opt_in
    _stdout, stderr, status = run_cli('check-ordinary-continuation',
      ['--experimental', 'missing.gguf', 'missing.bin', 'missing-reference', '0', '1', 'strict'],
      {'CITRON_RDNA4_PREFILL_DELTA' => 'scalar'})
    refute_predicate status, :success?
    refute_match(/requires --experimental/, stderr)
    assert_match(/citron_native|missing\.gguf/, stderr)
  end

  def test_continuation_cli_default_path_is_not_rejected
    _stdout, stderr, _status = run_cli('check-ordinary-continuation',
      ['missing.gguf', 'missing.bin', 'missing-reference', '0', '1', 'strict'], {})
    refute_match(/requires --experimental/, stderr)
  end
end
