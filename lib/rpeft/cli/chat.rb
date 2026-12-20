# frozen_string_literal: true

module RPEFT
  module CLI
    # @api private
    #
    # A conversation with a model, loaded once, line by line from stdin. Only the replies go to stdout; with
    # a terminal as stdin, the prompt and what else is said go to stderr.
    class Chat < Command
      include GenerationOptions

      # A reply cut short at the 64 tokens of `rpeft generate` would be of little use in a conversation.
      MAX_NEW_TOKENS = 512

      private

      def option_parser(options)
        OptionParser.new do |o|
          o.banner = 'Usage: rpeft chat {--model DIR_OR_ID | --adapter DIR} [options]'
          model_options(o, options)
          o.on('--system TEXT', 'System message to start the conversation with') do |v|
            options[:system] = v
          end
          generation_options(o, options, max_new_tokens: MAX_NEW_TOKENS)
        end
      end

      def execute(options)
        decoding = {max_new_tokens: MAX_NEW_TOKENS, **options.slice(*DECODING_OPTIONS)}
        # Before the model is loaded, which may take minutes, and even when no message follows.
        Generation.validate(*decoding.values_at(*DECODING_OPTIONS))
        model = target(options)
        note_other_training(model)

        model.open(**options.slice(*LOADING_OPTIONS)) do |loaded|
          converse(loaded, options[:system], decoding)
        end
        0
      end

      def converse(loaded, system, decoding)
        opening = system ? [{role: 'system', content: system}] : []
        transcript = opening
        tell 'Type a message. /clear starts over, /exit or Ctrl-D ends.'

        while (line = read_line)
          case line.strip
          when '' then next
          when '/exit' then break
          when '/clear'
            transcript = opening
            tell 'Started over.'
          else
            question = {role: 'user', content: line}
            reply = reply_to([*transcript, question], loaded, decoding)
            transcript = [*transcript, question, {role: 'assistant', content: reply}] if reply
          end
        end
      end

      # The reply, or nil for one that was stopped or failed, which leaves the conversation where it was. A script has
      # nobody to go on after either, so there both end the command.
      def reply_to(messages, loaded, decoding)
        print_as_written do |on_text|
          loaded.chat(messages, **decoding, &on_text)
        end
      rescue Interrupt
        raise unless interactive?

        # The terminal shows ^C where the cursor was.
        tell "\nStopped. This message and its reply are left out of the conversation."
      rescue GenerationError => e
        raise unless interactive?

        @err.puts "rpeft: #{printable(e.message)}"
      end

      def read_line
        if interactive?
          @err.print '> '
          @err.flush
        end
        line = @input.gets
        # Ctrl-D leaves the cursor behind the prompt.
        return tell('') unless line

        line.dup.force_encoding(Encoding::UTF_8).scrub.chomp
      end

      def tell(text)
        @err.puts text if interactive?
      end

      def interactive?
        @input.tty?
      end

      def note_other_training(model)
        training = model.is_a?(Model) ? {'dataset_format' => model.dataset_format} : model.metadata['training']
        format = training['dataset_format'] if training.is_a?(Hash)
        return unless %w(text instruction).include?(format)

        @err.puts "rpeft: this model was trained on #{format} examples, not on chats, so it may answer better to a prompt " \
                  'written like those, given to `rpeft generate`'
      end
    end
  end
end
