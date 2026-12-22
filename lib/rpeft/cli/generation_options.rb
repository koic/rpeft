# frozen_string_literal: true

module RPEFT
  module CLI
    # @api private
    #
    # What `rpeft generate` and `rpeft chat` share: which model to load, how to load it, and how to decode.
    module GenerationOptions
      DEVICES = %w(auto cuda mps cpu).freeze
      LOADING_OPTIONS = %i(device quantization).freeze
      DECODING_OPTIONS = %i(max_new_tokens temperature top_p seed).freeze

      private

      def model_options(parser, options)
        parser.on('--model MODEL', 'Model directory or Hugging Face model id (base model override with --adapter)') do |v|
          options[:model] = v
        end
        parser.on('--adapter ADAPTER', 'LoRA adapter (directory or Hugging Face id), applied on top of its base model without merging') do |v|
          options[:adapter] = v
        end
      end

      def generation_options(parser, options, max_new_tokens:)
        parser.on('--max-new-tokens N', Integer, "Maximum number of tokens to generate (default: #{max_new_tokens})") do |v|
          options[:max_new_tokens] = v
        end
        parser.on('--temperature F', Float, 'Sampling temperature (default: greedy decoding)') do |v|
          options[:temperature] = v
        end
        parser.on('--top-p F', Float, 'Nucleus sampling threshold') do |v|
          options[:top_p] = v
        end
        parser.on('--seed N', Integer, 'Random seed for sampling') do |v|
          options[:seed] = v
        end
        parser.on('--device DEVICE', DEVICES, 'auto, cuda, mps, or cpu (default: auto)') do |v|
          options[:device] = v.to_sym
        end
        parser.on('--quantization TYPE', Quantization::TYPES.map(&:to_s), 'Load the model quantized, in nf4 (4-bit, needs bitsandbytes); not with --adapter') do |v|
          options[:quantization] = v.to_sym
        end
      end

      def usage_violation(options)
        return 'missing required option(s): --model or --adapter' unless options[:model] || options[:adapter]
        return '--quantization cannot be combined with --adapter, which loads its base model as it was trained' if options[:adapter] && options[:quantization]

        nil
      end

      def target(options)
        return LoRA::Adapter.load(options[:adapter], base_model: options[:model]) if options[:adapter]

        Model.new(path: options[:model])
      end

      # Prints the text given to the block it yields as it is written, ending the line as puts would end the whole.
      # A text cut short by an error or an interrupt has its line ended too, so that what comes next starts its own.
      def print_as_written
        last = nil
        completed = false
        result = yield(lambda do |text|
          @out.print printable(text)
          @out.flush
          last = text
        end)
        completed = true
        result
      ensure
        @out.puts if (last || completed) && !last&.end_with?("\n")
      end
    end
  end
end
