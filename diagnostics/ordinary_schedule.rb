# Shared graph-construction policy for ordinary numerical diagnostics.
module OrdinarySchedule
  MODES = %w[production known-length].freeze
  module_function

  def prompt_tokens(mode, count)
    raise ArgumentError, 'invalid schedule' unless MODES.include?(mode)
    raise ArgumentError, 'invalid prefill count' unless count.is_a?(Integer) && count.positive?
    mode == 'production' ? nil : count
  end
end
