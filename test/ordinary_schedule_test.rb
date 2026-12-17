require 'minitest/autorun'
require_relative '../diagnostics/ordinary_schedule'

class OrdinaryScheduleTest < Minitest::Test
  def test_production_graph_is_length_independent
    [23, 32, 33, 4096, 4097, 22000].each do |count|
      assert_nil OrdinarySchedule.prompt_tokens('production', count)
    end
  end

  def test_known_length_preserves_historical_graph
    [23, 32, 4096].each do |count|
      assert_equal count, OrdinarySchedule.prompt_tokens('known-length', count)
    end
  end

  def test_invalid_inputs
    assert_raises(ArgumentError) { OrdinarySchedule.prompt_tokens('unknown', 23) }
    [nil, 0, -1, 1.5, '23'].each do |count|
      assert_raises(ArgumentError) { OrdinarySchedule.prompt_tokens('production', count) }
    end
  end
end
