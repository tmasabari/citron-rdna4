require 'minitest/autorun'
require_relative '../lib/citron/prefill_policy'

class PrefillInt8Test < Minitest::Test
  def setup
    @env = { 'CITRON_RDNA4_PREFILL_MATH' => 'int8', 'CITRON_RDNA4_PREFILL_INT8_VALIDATED' => '1', 'CITRON_RDNA4_PREFILL_INT8_BACKEND' => 'dp4a' }
  end

  def test_default_is_fp16
    assert_equal 'fp16', Citron::PrefillPolicy.prefill_math({})
    assert_nil Citron::PrefillPolicy.int8_routed_shader(50, 53, {})
  end

  def test_disabled_without_validation_ack
    env = { 'CITRON_RDNA4_PREFILL_MATH' => 'int8' }
    assert_nil Citron::PrefillPolicy.int8_routed_shader(50, 53, env)
  end

  def test_int8_iq3_xxs_gate_and_up
    assert_equal 'qwen4_routed_int8',
      Citron::PrefillPolicy.int8_routed_shader(32+18, 32+18, @env)
  end

  def test_int8_iq3s
    assert_equal 'qwen4_routed_int8',
      Citron::PrefillPolicy.int8_routed_shader(32+21, 32+21, @env)
  end

  def test_int8_fp32_output_single_matrix
    assert_equal 'qwen4_routed_int8',
      Citron::PrefillPolicy.int8_routed_shader(32+18, 0, @env)
  end

  def test_int8_rejects_unsupported_gate_format
    assert_nil Citron::PrefillPolicy.int8_routed_shader(32+12, 32+18, @env) # Q4_K
  end

  def test_int8_rejects_unsupported_up_format
    assert_nil Citron::PrefillPolicy.int8_routed_shader(32+18, 32+13, @env) # Q5_K
  end

  def test_auto_conservatively_uses_fp16
    assert_nil Citron::PrefillPolicy.int8_routed_shader(50, 53, { 'CITRON_RDNA4_PREFILL_MATH' => 'auto' })
  end

  def test_invalid_math_env_raises
    assert_raises(ArgumentError) do
      Citron::PrefillPolicy.prefill_math({ 'CITRON_RDNA4_PREFILL_MATH' => 'fp8' })
    end
  end

  def test_fp16_math_ignores_formats
    assert_nil Citron::PrefillPolicy.int8_routed_shader(50, 53, { 'CITRON_RDNA4_PREFILL_MATH' => 'fp16' })
  end

  # FIX09: explicit device-capability gate. '0' must refuse the int8 kernel.
  def test_int8_capability_zero_blocks_selection
    env = @env.merge('CITRON_RDNA4_PREFILL_INT8_CAPABLE' => '0')
    assert_nil Citron::PrefillPolicy.int8_routed_shader(32+18, 32+18, env)
    assert_match(/cooperative-matrix/, Citron::PrefillPolicy.int8_unsupported_reason(32+18, 32+18, env))
  end

  # FIX10: unsupported explicit INT8 reports a reason instead of silent fallback.
  def test_int8_unsupported_reason_for_iq2_xxs_gate_up
    reason = Citron::PrefillPolicy.int8_unsupported_reason(32+16, 32+16, @env) # IQ2_XXS, as in GSQ-RCO
    assert reason
    assert_match(/not in INT8_ROUTED_FORMATS/, reason)
  end

  def test_int8_unsupported_reason_nil_when_supported
    assert_nil Citron::PrefillPolicy.int8_unsupported_reason(32+18, 32+18, @env)
  end

  def test_int8_unsupported_reason_missing_ack
    env = { 'CITRON_RDNA4_PREFILL_MATH' => 'int8' }
    assert_match(/acknowledgement/, Citron::PrefillPolicy.int8_unsupported_reason(32+18, 32+18, env))
  end
end

class PrefillInt8CapabilityEnforcementTest < Minitest::Test
  def setup
    @coop_env = {
      'CITRON_RDNA4_PREFILL_MATH' => 'int8',
      'CITRON_RDNA4_PREFILL_INT8_VALIDATED' => '1',
      'CITRON_RDNA4_PREFILL_INT8_CAPABLE' => '1'
    }
  end

  def test_default_int8_backend_is_coop
    assert_equal 'qwen4_routed_int8_coop',
      Citron::PrefillPolicy.int8_routed_shader(32 + 18, 32 + 18, @coop_env)
  end

  def test_device_capable_false_overrides_manual_env_ack
    assert_nil Citron::PrefillPolicy.int8_routed_shader(32 + 18, 32 + 18, @coop_env, device_capable: false)
    reason = Citron::PrefillPolicy.int8_unsupported_reason(32 + 18, 32 + 18, @coop_env, device_capable: false)
    assert_match(/native int8 cooperative-matrix/, reason)
  end

  def test_invalid_int8_capable_flag_raises
    assert_raises(ArgumentError) do
      Citron::PrefillPolicy.int8_capable?({ 'CITRON_RDNA4_PREFILL_INT8_CAPABLE' => 'yes' })
    end
  end

  def test_invalid_int8_backend_raises_eagerly_even_without_ack
    env = { 'CITRON_RDNA4_PREFILL_MATH' => 'int8', 'CITRON_RDNA4_PREFILL_INT8_BACKEND' => 'fp8' }
    assert_raises(ArgumentError) do
      Citron::PrefillPolicy.int8_routed_shader(32 + 18, 32 + 18, env)
    end
  end
end

class PrefillInt8GsqRcoFormatsTest < Minitest::Test
  def setup
    @coop_env = {
      'CITRON_RDNA4_PREFILL_MATH' => 'int8',
      'CITRON_RDNA4_PREFILL_INT8_VALIDATED' => '1',
      'CITRON_RDNA4_PREFILL_INT8_CAPABLE' => '1',
      'CITRON_RDNA4_PREFILL_INT8_BACKEND' => 'coop'
    }
    @dp4a_env = @coop_env.merge('CITRON_RDNA4_PREFILL_INT8_BACKEND' => 'dp4a')
  end

  def test_coop_supports_all_compact_gsq_rco_iq2_and_iq3_formats
    [16, 17, 18, 21, 22].each do |fmt|
      assert_equal 'qwen4_routed_int8_coop',
        Citron::PrefillPolicy.int8_routed_shader(32 + fmt, 32 + fmt, @coop_env),
        "expected coop support for paired format #{fmt}"
      assert_equal 'qwen4_routed_int8_coop',
        Citron::PrefillPolicy.int8_routed_shader(32 + fmt, 0, @coop_env),
        "expected coop support for single format #{fmt}"
      assert_nil Citron::PrefillPolicy.int8_unsupported_reason(32 + fmt, 32 + fmt, @coop_env)
    end
  end

  def test_dp4a_still_rejects_iq2_formats
    [16, 17, 22].each do |fmt|
      assert_nil Citron::PrefillPolicy.int8_routed_shader(32 + fmt, 32 + fmt, @dp4a_env)
      assert_match(/INT8_ROUTED_FORMATS/, Citron::PrefillPolicy.int8_unsupported_reason(32 + fmt, 32 + fmt, @dp4a_env))
    end
  end

  def test_coop_rejects_non_compact_iq1_m_and_q4_k
    [29, 12].each do |fmt|
      assert_nil Citron::PrefillPolicy.int8_routed_shader(32 + fmt, 32 + fmt, @coop_env)
      assert_match(/INT8_COOP_ROUTED_FORMATS/, Citron::PrefillPolicy.int8_unsupported_reason(32 + fmt, 32 + fmt, @coop_env))
    end
  end
end

class PrefillInt8DenseTest < Minitest::Test
  def setup
    @env = {
      'CITRON_RDNA4_PREFILL_MATH' => 'int8',
      'CITRON_RDNA4_PREFILL_INT8_DENSE_VALIDATED' => '1',
      'CITRON_RDNA4_PREFILL_INT8_CAPABLE' => '1'
    }
  end

  def test_default_is_fp16_and_dense_requires_dedicated_ack
    assert_nil Citron::PrefillPolicy.dense_int8_shader(32 + 8, {})
    env = { 'CITRON_RDNA4_PREFILL_MATH' => 'int8' }
    assert_nil Citron::PrefillPolicy.dense_int8_shader(32 + 8, env)
    assert_match(/DENSE_VALIDATED/, Citron::PrefillPolicy.dense_int8_unsupported_reason(32 + 8, env))
  end

  def test_dense_supports_q8_q4_q5_iq4_xs
    [8, 12, 13, 23].each do |fmt|
      assert_equal 'qwen4_dense_int8_coop',
        Citron::PrefillPolicy.dense_int8_shader(32 + fmt, @env),
        "expected dense INT8 for format #{fmt}"
      assert_nil Citron::PrefillPolicy.dense_int8_unsupported_reason(32 + fmt, @env)
    end
  end

  def test_dense_rejects_q6_and_routed_compact_formats
    [14, 16, 17, 18, 21, 22].each do |fmt| # Q6_K + routed compact formats
      assert_nil Citron::PrefillPolicy.dense_int8_shader(32 + fmt, @env)
      assert_match(/DENSE_INT8_FORMATS/, Citron::PrefillPolicy.dense_int8_unsupported_reason(32 + fmt, @env))
    end
  end

  def test_dense_rejects_non_coop_backend
    env = @env.merge('CITRON_RDNA4_PREFILL_INT8_BACKEND' => 'dp4a')
    assert_nil Citron::PrefillPolicy.dense_int8_shader(32 + 8, env)
    assert_match(/BACKEND=coop/, Citron::PrefillPolicy.dense_int8_unsupported_reason(32 + 8, env))
  end

  def test_dense_device_capable_false_overrides_ack
    assert_nil Citron::PrefillPolicy.dense_int8_shader(32 + 8, @env, device_capable: false)
    reason = Citron::PrefillPolicy.dense_int8_unsupported_reason(32 + 8, @env, device_capable: false)
    assert_match(/native int8 cooperative-matrix/, reason)
  end

  def test_dense_auto_stays_fp16
    env = @env.merge('CITRON_RDNA4_PREFILL_MATH' => 'auto')
    assert_nil Citron::PrefillPolicy.dense_int8_shader(32 + 8, env)
  end

  def test_dense_preserves_compact_routed_selection
    # Routed compact formats keep using qwen4_routed_int8_coop, never dense.
    routed_env = @env.merge('CITRON_RDNA4_PREFILL_INT8_VALIDATED' => '1')
    assert_equal 'qwen4_routed_int8_coop',
      Citron::PrefillPolicy.int8_routed_shader(32 + 18, 32 + 18, routed_env)
  end

  def test_dense_symmetric_only_isolates_q8_and_iq4_xs_from_q4k_q5k
    sym_env = @env.merge('CITRON_RDNA4_PREFILL_INT8_DENSE_SYMMETRIC_ONLY' => '1')
    [8, 23].each do |fmt|
      assert_equal 'qwen4_dense_int8_coop',
        Citron::PrefillPolicy.dense_int8_shader(32 + fmt, sym_env)
      assert_nil Citron::PrefillPolicy.dense_int8_unsupported_reason(32 + fmt, sym_env)
    end
    [12, 13].each do |fmt|
      assert_nil Citron::PrefillPolicy.dense_int8_shader(32 + fmt, sym_env)
      assert_match(/DENSE_INT8_SYMMETRIC_FORMATS/, Citron::PrefillPolicy.dense_int8_unsupported_reason(32 + fmt, sym_env))
    end
  end

  def test_dense_invalid_symmetric_only_flag_raises
    bad = @env.merge('CITRON_RDNA4_PREFILL_INT8_DENSE_SYMMETRIC_ONLY' => 'yes')
    assert_raises(ArgumentError) { Citron::PrefillPolicy.dense_int8_shader(32 + 8, bad) }
  end

  def test_dense_format_allowlist_single_and_paired
    q8 = @env.merge('CITRON_RDNA4_PREFILL_INT8_DENSE_FORMATS' => 'q8_0')
    assert_equal 'qwen4_dense_int8_coop', Citron::PrefillPolicy.dense_int8_shader(32 + 8, q8)
    assert_nil Citron::PrefillPolicy.dense_int8_shader(32 + 23, q8)
    assert_match(/DENSE_FORMATS/, Citron::PrefillPolicy.dense_int8_unsupported_reason(32 + 23, q8))

    iq = @env.merge('CITRON_RDNA4_PREFILL_INT8_DENSE_FORMATS' => 'iq4_xs')
    assert_equal 'qwen4_dense_int8_coop', Citron::PrefillPolicy.dense_int8_shader(32 + 23, iq)
    assert_nil Citron::PrefillPolicy.dense_int8_shader(32 + 8, iq)

    pair = @env.merge('CITRON_RDNA4_PREFILL_INT8_DENSE_FORMATS' => 'q4_k,q5_k')
    [12, 13].each do |fmt|
      assert_equal 'qwen4_dense_int8_coop', Citron::PrefillPolicy.dense_int8_shader(32 + fmt, pair)
    end
    [8, 23].each do |fmt|
      assert_nil Citron::PrefillPolicy.dense_int8_shader(32 + fmt, pair)
      assert_match(/DENSE_FORMATS/, Citron::PrefillPolicy.dense_int8_unsupported_reason(32 + fmt, pair))
    end

    override = @env.merge(
      'CITRON_RDNA4_PREFILL_INT8_DENSE_FORMATS' => 'q8_0',
      'CITRON_RDNA4_PREFILL_INT8_DENSE_SYMMETRIC_ONLY' => '1'
    )
    assert_equal 'qwen4_dense_int8_coop', Citron::PrefillPolicy.dense_int8_shader(32 + 8, override)
    assert_nil Citron::PrefillPolicy.dense_int8_shader(32 + 23, override)
  end

  def test_dense_format_allowlist_all_and_symmetric
    all = @env.merge('CITRON_RDNA4_PREFILL_INT8_DENSE_FORMATS' => 'all')
    [8, 12, 13, 23].each do |fmt|
      assert_equal 'qwen4_dense_int8_coop', Citron::PrefillPolicy.dense_int8_shader(32 + fmt, all)
    end

    sym = @env.merge('CITRON_RDNA4_PREFILL_INT8_DENSE_FORMATS' => 'symmetric')
    [8, 23].each do |fmt|
      assert_equal 'qwen4_dense_int8_coop', Citron::PrefillPolicy.dense_int8_shader(32 + fmt, sym)
    end
    [12, 13].each do |fmt|
      assert_nil Citron::PrefillPolicy.dense_int8_shader(32 + fmt, sym)
      assert_match(/DENSE_FORMATS/, Citron::PrefillPolicy.dense_int8_unsupported_reason(32 + fmt, sym))
    end
  end

  def test_dense_invalid_format_allowlist_raises
    bad = @env.merge('CITRON_RDNA4_PREFILL_INT8_DENSE_FORMATS' => 'q6_k')
    assert_raises(ArgumentError) { Citron::PrefillPolicy.dense_int8_shader(32 + 8, bad) }
  end
end
