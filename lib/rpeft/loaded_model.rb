# frozen_string_literal: true

module RPEFT
  # A model kept loaded for many generations, returned or yielded by Model#open and LoRA::Adapter#open, where #generate
  # and #chat load it anew for every call.
  #
  # It generates by the same code and options as Model#generate and #chat, but a model that keeps state between calls,
  # such as a static cache, may answer otherwise than one freshly loaded. It holds the model's memory until it is
  # closed, and is used only from the thread and process that opened it, the ones RPEFT first used Python from.
  class LoadedModel
    class << self
      # @api private
      #
      # The device may still be auto, which the backend resolves as it loads: resolving it here would reach Python
      # before the backend has checked that this is Python's thread.
      #
      # Interrupts wait from the loading until the model can be closed, so that none leaves it loaded with nothing to
      # close it; within the block they arrive as usual.
      def open(loading)
        backend = RPEFT.backend

        Thread.handle_interrupt(Object => :never) do
          loaded = new(backend, backend.open_model(loading)['handle'])
          return loaded unless block_given?

          block_error = nil
          begin
            Thread.handle_interrupt(Object => :immediate) do
              yield loaded
            end
          rescue Exception => e # rubocop:disable Lint/RescueException
            block_error = e
            raise
          ensure
            close(loaded, block_error)
          end
        end
      end

      private

      # A failure to clean up after closing is raised, unless the block already raised something: the caller has to see
      # that, so the failure is then only a warning.
      def close(loaded, block_error)
        loaded.close
      rescue StandardError => e
        raise unless block_error

        warn "rpeft: cleaning up after the closed model failed: #{e.message.inspect}"
      end
    end

    def initialize(backend, handle)
      @backend = backend
      @handle = handle
      @closed = false
    end

    # Generates a completion for the prompt, as Model#generate does, giving it to a block piece by piece.
    def generate(prompt, max_new_tokens: 64, temperature: nil, top_p: nil, seed: nil, &on_text)
      run(prompt: prompt, max_new_tokens: max_new_tokens, temperature: temperature, top_p: top_p, seed: seed, &on_text)
    end

    # Continues a chat transcript and returns the assistant's reply, as Model#chat does.
    def chat(messages, max_new_tokens: 64, temperature: nil, top_p: nil, seed: nil, &on_text)
      run(messages: messages, max_new_tokens: max_new_tokens, temperature: temperature, top_p: top_p, seed: seed, &on_text)
    end

    # Frees the model; closing it again does nothing. The model is closed even when cleaning up after it fails, which
    # is then raised. Only use from another thread or process leaves it open, as nothing reaches Python then.
    def close
      return if closed?

      Thread.handle_interrupt(Object => :never) do
        begin
          @backend.close_model('handle' => @handle)
        rescue ConfigurationError
          raise
        rescue StandardError
          @closed = true
          raise
        end
        @closed = true
      end
      nil
    end

    def closed?
      @closed
    end

    def inspect
      "#<#{self.class.name} #{closed? ? 'closed' : 'open'}>"
    end

    # A copy would share the model but not whether it is closed.
    def initialize_copy(_original)
      raise TypeError, "can't copy #{self.class.name}"
    end

    private

    def run(max_new_tokens:, temperature:, top_p:, seed:, prompt: nil, messages: nil, &on_text)
      raise ConfigurationError, 'the model is closed' if closed?

      request = Generation.request_for(
        prompt: prompt, messages: messages, max_new_tokens: max_new_tokens, temperature: temperature, top_p: top_p, seed: seed
      )
      @backend.generate_loaded(request.merge('handle' => @handle), &on_text)['completion']
    end
  end
end
