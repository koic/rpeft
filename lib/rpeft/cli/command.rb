# frozen_string_literal: true

require 'optparse'

module RPEFT
  module CLI
    # @api private
    class Command
      def self.run(argv, out: $stdout, err: $stderr, input: $stdin)
        new(out: out, err: err, input: input).run(argv)
      end

      def initialize(out:, err:, input: $stdin)
        @out = out
        @err = err
        @input = input
      end

      def run(argv)
        options = {}
        parser = option_parser(options)
        help_requested = false
        parser.on_tail('-h', '--help', 'Show this help') do
          help_requested = true
        end

        begin
          parser.parse(argv)
        rescue OptionParser::ParseError => e
          return usage_error(e.message, parser)
        end
        if help_requested
          @out.puts parser
          return 0
        end

        missing = required_options_for(options).reject { |key| options.key?(key) }
        return usage_error("missing required option(s): #{format_options(missing)}", parser) unless missing.empty?

        violation = usage_violation(options)
        return usage_error(violation, parser) if violation

        execute(options) || 0
      rescue Error => e
        tell_error(e.message)
        1
      end

      private

      # Control characters other than newline and tab, made visible as \xNN. Model output and messages
      # carried over from Python are arbitrary text, and a terminal would act on an escape sequence in them
      # (moving the cursor, rewriting the screen or the clipboard) instead of showing it.
      def printable(text)
        text.to_s.scrub.gsub(/[\x00-\x08\x0B-\x1F\x7F\u0080-\u009F]/) { |char| format('\\x%02X', char.ord) }
      end

      # Later lines are set in, so that none of a message, which may quote a config or a server, reads as one of the tool's own.
      def tell_error(message)
        @err.puts "rpeft: #{printable(message).strip.gsub(/\R/, "\n  ")}"
      end

      # On one line, whatever the text holds, so that none can pass for another line of a report.
      def one_line(text)
        printable(text.to_s.gsub("\n", '\\n'))
      end

      def required_options
        []
      end

      # Commands override this when what is required depends on the other options given.
      def required_options_for(_options)
        required_options
      end

      # Commands override this for constraints that a required-option list cannot express;
      # a String return value is a usage error.
      def usage_violation(_options)
        nil
      end

      def usage_error(message, parser)
        tell_error(message)
        @err.puts parser
        2
      end

      def format_options(keys)
        keys.map { |key| "--#{key.to_s.tr('_', '-')}" }.join(', ')
      end
    end
  end
end
