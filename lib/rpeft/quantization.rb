# frozen_string_literal: true

module RPEFT
  # @api private
  #
  # How a model may be loaded quantized: a base model to train on, and any model to generate with.
  module Quantization
    # Kept in step with QUANTIZATIONS in python/rpeft_backend/_models.py.
    TYPES = %i(nf4).freeze

    module_function

    def validate(quantization)
      return if quantization.nil? || TYPES.include?(quantization)

      raise ConfigurationError, "quantization must be nil or one of #{TYPES.map(&:inspect).join(', ')}, got #{quantization.inspect}"
    end
  end
end
