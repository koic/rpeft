# frozen_string_literal: true

module RPEFT
  module CLI
    # @api private
    class Generate < Command
      include GenerationOptions

      REQUIRED_OPTIONS = %i(prompt).freeze

      private

      def option_parser(options)
        OptionParser.new do |o|
          o.banner = 'Usage: rpeft generate {--model DIR_OR_ID | --adapter DIR} --prompt TEXT [options]'
          model_options(o, options)
          o.on('--prompt TEXT', 'Prompt to complete') do |v|
            options[:prompt] = v
          end
          generation_options(o, options, max_new_tokens: 64)
        end
      end

      def required_options
        REQUIRED_OPTIONS
      end

      def execute(options)
        generate_options = options.slice(*LOADING_OPTIONS, *DECODING_OPTIONS)
        model = target(options)
        print_as_written do |on_text|
          model.generate(options[:prompt], **generate_options, &on_text)
        end

        0
      end
    end
  end
end
