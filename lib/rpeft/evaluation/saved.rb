# frozen_string_literal: true

require 'json'

module RPEFT
  class Evaluation
    # @api private
    #
    # An evaluation kept in a file, one line of JSON for each example, as Evaluation#save and `rpeft evaluate --output` write it.
    module Saved
      module_function

      # The path of a file to create, checked before the work that fills it.
      def new_path(value)
        path = begin
          File.expand_path(Arguments.path(value, 'output'))
        rescue ArgumentError
          raise ConfigurationError, "output #{value.inspect} cannot be expanded to a path"
        end
        raise ConfigurationError, "output directory #{one_line(File.dirname(path))} does not exist" unless File.directory?(File.dirname(path))
        raise ConfigurationError, "output #{one_line(path)} already exists; remove it or choose another path" if taken?(path)

        path
      end

      # Exclusively and readable by the owner alone: the answers repeat the dataset, which may be private, and
      # nothing already at the path, a link included, is followed or overwritten.
      def create(path)
        File.open(path, File::WRONLY | File::CREAT | File::EXCL, 0o600)
      rescue Errno::EEXIST
        raise ConfigurationError, "output #{one_line(path)} already exists; remove it or choose another path"
      rescue SystemCallError => e
        raise ConfigurationError, "could not create output #{one_line(path)}: #{one_line(e.message)}"
      end

      def line(example)
        JSON.generate(example.to_h)
      end

      # The answers of the given side, :fine_tuned of an adapter or :answer of a model in Ollama, each as an Array of the
      # prompt and an Answer that is not scored.
      def read(value, side)
        path = begin
          File.expand_path(Arguments.path(value, 'the earlier evaluation'))
        rescue ArgumentError
          raise ConfigurationError, "the path of the earlier evaluation, #{value.inspect}, cannot be expanded"
        end

        answers = File.foreach(path, encoding: Encoding::UTF_8).with_index(1).map { |line, number|
          entry(line, side) { |problem| raise ConfigurationError, "#{one_line(path)}, line #{number}: #{problem}" }
        }
        raise ConfigurationError, "#{one_line(path)} holds no evaluation; it is empty" if answers.empty?

        answers
      rescue SystemCallError => e
        raise ConfigurationError, "the earlier evaluation cannot be read: #{one_line(e.message)}"
      end

      # A name with a newline could otherwise pass for a line of a report.
      def one_line(text)
        text.to_s.scrub.gsub(/[[:cntrl:]]/) { |char| char.dump[1..-2] }
      end

      def taken?(path)
        # A link counts, even one to nothing, as creating the file would go where it leads.
        File.lstat(path)
        true
      rescue Errno::ENOENT
        false
      rescue SystemCallError => e
        raise ConfigurationError, "could not check output #{one_line(path)}: #{one_line(e.message)}"
      end
      private_class_method :taken?

      def entry(line, side, &refuse)
        content = parse(line)
        refuse.call('not an example of an evaluation, or not a whole one') unless content.is_a?(Hash) && prompt?(content['prompt'])

        given = content[side.to_s]
        other = SIDES.keys.find { |key| key != side && content.key?(key.to_s) }
        refuse.call("an evaluation of #{SIDES[other]}, which is asked in another form than #{SIDES[side]}, so the two cannot be compared") if other && !given
        refuse.call('no answer of the model in it, or not a whole one') unless answer?(given)

        [content['prompt'], Answer.new(text: given['text'], new_tokens: given['new_tokens'], cut_off: given['cut_off'])]
      end
      private_class_method :entry

      def parse(line)
        JSON.parse(line) if line.valid_encoding?
      rescue JSON::ParserError
        nil
      end
      private_class_method :parse

      def answer?(value)
        value.is_a?(Hash) && text?(value['text']) && (value['new_tokens'].nil? || value['new_tokens'].is_a?(Integer)) && [true, false].include?(value['cut_off'])
      end
      private_class_method :answer?

      # A String, or the messages of a chat that Ollama was asked.
      def prompt?(value)
        return text?(value) unless value.is_a?(Array)

        !value.empty? && value.all? { |message| message.is_a?(Hash) && text?(message['role']) && text?(message['content']) }
      end
      private_class_method :prompt?

      # JSON may let a lone surrogate through, such as \ud800, which is no text.
      def text?(value)
        value.is_a?(String) && value.valid_encoding?
      end
      private_class_method :text?
    end
  end
end
