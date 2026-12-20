# frozen_string_literal: true

module RPEFT
  module CLI
    # @api private
    class Generate < Command
      REQUIRED_OPTIONS = %i(prompt).freeze
      PASSTHROUGH_OPTIONS = %i(max_new_tokens device temperature top_p seed quantization).freeze
      DEVICES = %w(auto cuda mps cpu).freeze

      private

      def option_parser(options)
        OptionParser.new do |o|
          o.banner = 'Usage: rpeft generate {--model DIR_OR_ID | --adapter DIR} --prompt TEXT [options]'
          o.on('--model MODEL', 'Model directory or Hugging Face model id (base model override with --adapter)') do |v|
            options[:model] = v
          end
          o.on('--adapter DIR', 'LoRA adapter directory, applied on top of its base model without merging') do |v|
            options[:adapter] = v
          end
          o.on('--prompt TEXT', 'Prompt to complete') do |v|
            options[:prompt] = v
          end
          o.on('--max-new-tokens N', Integer, 'Maximum number of tokens to generate (default: 64)') do |v|
            options[:max_new_tokens] = v
          end
          o.on('--temperature F', Float, 'Sampling temperature (default: greedy decoding)') do |v|
            options[:temperature] = v
          end
          o.on('--top-p F', Float, 'Nucleus sampling threshold') do |v|
            options[:top_p] = v
          end
          o.on('--seed N', Integer, 'Random seed for sampling') do |v|
            options[:seed] = v
          end
          o.on('--device DEVICE', DEVICES, 'auto, cuda, mps, or cpu (default: auto)') do |v|
            options[:device] = v.to_sym
          end
          o.on('--quantization TYPE', Quantization::TYPES.map(&:to_s),
               'Load the model quantized, in nf4 (4-bit, needs bitsandbytes); not with --adapter') do |v|
            options[:quantization] = v.to_sym
          end
        end
      end

      def required_options
        REQUIRED_OPTIONS
      end

      def usage_violation(options)
        return 'missing required option(s): --model or --adapter' unless options[:model] || options[:adapter]
        return '--quantization cannot be combined with --adapter, which loads its base model as it was trained' if options[:adapter] && options[:quantization]

        nil
      end

      def execute(options)
        generate_options = {}
        PASSTHROUGH_OPTIONS.each do |key|
          generate_options[key] = options[key] if options.key?(key)
        end

        target = if options[:adapter]
          LoRA::Adapter.load(options[:adapter], base_model: options[:model])
        else
          Model.new(path: options[:model])
        end

        last = nil
        target.generate(options[:prompt], **generate_options) do |text|
          @out.print printable(text)
          @out.flush
          last = text
        end
        # As puts would end the whole text.
        @out.puts unless last&.end_with?("\n")

        0
      end
    end
  end
end
