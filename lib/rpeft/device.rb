# frozen_string_literal: true

module RPEFT
  # @api private
  module Device
    def self.resolve(device)
      device = validate(device)
      device == :auto ? RPEFT.device : device
    end

    # The device as a Symbol, :auto left for the backend to resolve, without reaching the backend.
    def self.validate(device)
      device = device.to_sym if device.is_a?(String)
      return device if device.is_a?(Symbol) && (device == :auto || DEVICES.include?(device))

      raise ConfigurationError, "unknown device: #{device.inspect} (expected :auto, :cuda, :mps, or :cpu)"
    end
  end
end
