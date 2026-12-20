# frozen_string_literal: true

module RPEFT
  # @api private
  #
  # Shared request building for text generation. Model#generate runs
  # a standalone model; Adapter#generate adds adapter_path so the backend
  # applies the adapter on top of the base model without merging.
  #
  # Exactly one of prompt: and messages: is given. With messages: the backend renders
  # the transcript with the tokenizer's chat template before generating.
  module Generation
    # What torch.manual_seed takes.
    SEEDS = (-(2**63)..((2**64) - 1))

    module_function

    def run(model:, prompt: nil, messages: nil, max_new_tokens: 64, device: :auto, temperature: nil, top_p: nil, seed: nil, adapter_path: nil, quantization: nil, &on_text)
      # Everything is validated before Device.resolve, which reaches the backend:
      # a bad argument should not cost a Python round trip.
      request = request_for(prompt: prompt, messages: messages, max_new_tokens: max_new_tokens, temperature: temperature, top_p: top_p, seed: seed)
      Quantization.validate(quantization)
      loading = loading_for(model: model, device: Device.resolve(device), adapter_path: adapter_path, quantization: quantization)

      RPEFT.backend.generate(loading.merge(request), &on_text)['completion']
    end

    # What a generation asks for, validated: the input and how to decode it. Shared with LoadedModel.
    def request_for(prompt:, messages:, max_new_tokens:, temperature:, top_p:, seed:)
      validate(max_new_tokens, temperature, top_p, seed)

      request = {'max_new_tokens' => max_new_tokens}.merge(input_for(prompt, messages))
      request['temperature'] = temperature if temperature
      request['top_p'] = top_p if top_p
      request['seed'] = seed if seed
      request
    end

    # The model to load and how, for values already validated. Shared with LoadedModel.
    def loading_for(model:, device:, adapter_path: nil, quantization: nil)
      loading = {'model' => model, 'device' => device.to_s, 'trust_remote_code' => false}
      loading['adapter_path'] = adapter_path if adapter_path
      loading['quantization'] = quantization.to_s if quantization
      loading
    end

    def input_for(prompt, messages)
      unless messages
        return {'prompt' => prompt} if prompt.is_a?(String) && !prompt.empty?

        raise ConfigurationError, "prompt must be a non-empty String, got #{prompt.inspect}"
      end
      return {'messages' => messages} if Messages.valid?(messages)

      raise ConfigurationError, "messages must be a non-empty Array of Hashes with a role of system, user, or assistant and String content, got #{messages.inspect}"
    end

    def validate(max_new_tokens, temperature, top_p, seed)
      if !max_new_tokens.is_a?(Integer) || !max_new_tokens.positive?
        raise ConfigurationError, "max_new_tokens must be a positive Integer, got #{max_new_tokens.inspect}"
      end

      if temperature && !(temperature.is_a?(Numeric) && temperature.positive? && temperature.finite?)
        raise ConfigurationError, "temperature must be a positive, finite number, got #{temperature.inspect}"
      end

      if top_p && !(top_p.is_a?(Numeric) && top_p.positive? && top_p <= 1)
        raise ConfigurationError, "top_p must be within (0.0, 1.0], got #{top_p.inspect}"
      end
      return if seed.nil? || (seed.is_a?(Integer) && SEEDS.cover?(seed))

      raise ConfigurationError, "seed must be an Integer from -2**63 to 2**64 - 1, got #{seed.inspect}"
    end
  end
end
