# frozen_string_literal: true

module RPEFT
  class Evaluation
    # What is compared of an evaluation, by the name of its answers.
    SIDES = {fine_tuned: 'an adapter', answer: 'a model in Ollama'}.freeze
    private_constant :SIDES

    # What changed since an earlier evaluation, of the questions that both hold. Returned by Evaluation#compare.
    class Comparison
      # A question answered rightly once and wrongly once: its example in the later evaluation, and the Answer before and after.
      Change = Struct.new(:example, :before, :after, keyword_init: true)

      # Those the later evaluation answers rightly and the earlier one did not, and the other way round.
      attr_reader :fixed, :broken

      # The number of questions compared, of those only the later evaluation holds, and of those only the earlier one holds.
      attr_reader :size, :added, :removed

      # @api private
      attr_reader :passed, :earlier_passed

      # @api private
      def initialize(changes, added:, removed:)
        @fixed = changes.select { |change| change.after.passed? && !change.before.passed? }.freeze
        @broken = changes.select { |change| change.before.passed? && !change.after.passed? }.freeze
        @passed = changes.count { |change| change.after.passed? }
        @earlier_passed = changes.count { |change| change.before.passed? }
        @size = changes.size
        @added = added
        @removed = removed
      end

      # The share of the questions compared that the later evaluation answers rightly, from 0.0 to 1.0.
      def score
        passed.fdiv(size)
      end

      # The same share for the earlier evaluation.
      def earlier_score
        earlier_passed.fdiv(size)
      end

      # Whether fewer of the questions are answered rightly than before.
      def worse?
        passed < earlier_passed
      end
    end

    # What an evaluation of an adapter and one of a model in Ollama have in common.
    module Comparing
      # Writes the examples with their answers to a new file that only its owner can read, one line of JSON each, and
      # returns its path. #compare takes it.
      def save(path)
        path = Saved.new_path(path)
        file = Saved.create(path)

        begin
          examples.each do |example|
            file.puts Saved.line(example)
          end
          file.close
        rescue SystemCallError => e
          raise ConfigurationError, "could not write output #{Saved.one_line(path)}: #{Saved.one_line(e.message)}"
        ensure
          file.close unless file.closed?
        end

        path
      end

      # Tells which questions are answered rightly now and were not in an earlier evaluation, and the other way round.
      # earlier is a file that #save or `rpeft evaluate --output` wrote, or an evaluation, of an adapter as this one is, or of
      # a model in Ollama as this one is.
      # Questions are matched by their prompt, wherever they stand. The earlier answers are scored again, by the scorer of
      # this evaluation against the answers it expects.
      def compare(earlier)
        compare_answers(answers_of(earlier))
      end

      # @api private
      #
      # Takes what Saved.read returns.
      def compare_answers(earlier)
        remaining = earlier.group_by(&:first).transform_values { |pairs| pairs.map(&:last) }
        before_and_after = examples.filter_map { |example|
          before = remaining[example.prompt]&.shift
          Comparison::Change.new(example: example, before: score_again(before, example.expected), after: example[side]) if before
        }
        if before_and_after.empty?
          raise ConfigurationError, 'the two evaluations have no question in common, by the prompts the model was given; ' \
                                    'they are of different datasets, or the prompts are made in another way since'
        end

        Comparison.new(before_and_after, added: examples.size - before_and_after.size, removed: remaining.values.sum(&:size))
      end

      # @api private
      def unscored_answers
        examples.map { |example| [example.prompt, example[side]] }
      end

      private

      def answers_of(earlier)
        return Saved.read(earlier, side) unless earlier.is_a?(Comparing)
        return earlier.unscored_answers if earlier.instance_of?(self.class)

        raise ConfigurationError, 'an evaluation of an adapter and one of a model in Ollama cannot be compared, as they are asked in different forms'
      end

      def score_again(answer, expected)
        RPEFT::Evaluation.answer(answer.to_h.transform_keys(&:to_s), expected, @scorer)
      end
    end
  end
end
