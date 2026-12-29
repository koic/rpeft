# frozen_string_literal: true

require_relative 'evaluation/comparison'
require_relative 'evaluation/saved'

module RPEFT
  # The answers of an adapter, and of its base model, to the same evaluation examples, each scored.
  # Returned by LoRA::Adapter#evaluate.
  class Evaluation
    include Comparing

    # An answer: its text, whether the scorer passed it, the tokens it took, and whether max_new_tokens cut it off
    # before the model stopped.
    Answer = Struct.new(:text, :passed, :new_tokens, :cut_off, keyword_init: true) do
      def passed?
        passed
      end

      def cut_off?
        cut_off
      end
    end

    # An example: its number out of the total, the prompt as the model was given it, the answer expected,
    # and the answers with the adapter (fine_tuned) and without it (baseline).
    Example = Struct.new(:number, :total, :prompt, :expected, :fine_tuned, :baseline, keyword_init: true) do
      def to_h
        super.merge(fine_tuned: fine_tuned.to_h, baseline: baseline.to_h)
      end
    end

    # Exact match, but for whitespace around the answer.
    EXACT_MATCH = ->(expected, actual) { expected.strip == actual.strip }

    # Adapters initialized this way change the base weights themselves, so disabling one does not give the base model back.
    WEIGHT_CHANGING_INITS = %w(pissa olora corda loftq).freeze

    # quantization is how the base model was loaded, for the baseline as for the adapter: nil, or :nf4 for 4-bit.
    attr_reader :examples, :quantization

    def initialize(examples:, quantization: nil, scorer: EXACT_MATCH)
      @examples = examples.freeze
      @scorer = scorer
      @quantization = quantization
    end

    # The share of examples the adapter answered as the scorer accepts, from 0.0 to 1.0.
    def fine_tuned_score
      score(&:fine_tuned)
    end

    # The same share for the base model.
    def baseline_score
      score(&:baseline)
    end

    def size
      examples.size
    end

    class << self
      # @api private
      def scorer(value)
        return EXACT_MATCH if value.nil?
        return value if value.respond_to?(:call)

        raise ConfigurationError, "scorer must respond to call, such as a lambda taking the expected and the actual answer, got #{value.inspect}"
      end

      # @api private
      def validate(max_new_tokens, limit)
        if !max_new_tokens.is_a?(Integer) || !max_new_tokens.positive?
          raise ConfigurationError, "max_new_tokens must be a positive Integer, got #{max_new_tokens.inspect}"
        end
        return if limit.nil? || (limit.is_a?(Integer) && limit.positive?)

        raise ConfigurationError, "limit must be a positive Integer or nil, got #{limit.inspect}"
      end

      # @api private
      #
      # The baseline comes from PEFT's disable_adapter, which gives the base model back only for an adapter that left
      # the base model alone. LoRA does, but trained biases (bias other than "none"), some initializations, and
      # replicated layers do not. The backend checks the weights the adapter saves the same way.
      def check_adapter_config(config)
        peft_type = config['peft_type']
        unless peft_type.nil? || peft_type == 'LORA'
          raise ConfigurationError, "evaluation takes a LoRA adapter, got a #{peft_type.inspect} adapter"
        end

        # PEFT replicates nothing for an empty list, as for none.
        replication = config['layer_replication']
        if replication && !(replication.respond_to?(:empty?) && replication.empty?)
          raise ConfigurationError, "the adapter replicates the base model's layers (layer_replication), which stay when it is disabled, " \
                                    'so its base model cannot be evaluated alongside it'
        end

        bias = config['bias']
        unless bias.nil? || bias == 'none'
          raise ConfigurationError, "the adapter trained the base model's biases (bias: #{bias.inspect}), which stay when it is disabled, " \
                                    'so its base model cannot be evaluated alongside it'
        end

        init = config['init_lora_weights']
        return unless init.is_a?(String) && WEIGHT_CHANGING_INITS.any? { |prefix| init.downcase.start_with?(prefix) }

        raise ConfigurationError, "the adapter was initialized with #{init}, which changes the base weights themselves, " \
                                  'so its base model cannot be evaluated alongside it; convert it as PEFT describes first'
      end

      # @api private
      #
      # recorded is the format the adapter was trained on, which the examples are to be asked in. An adapter that
      # recorded none, such as one from plain PEFT, or a value of no known format, puts no constraint on them.
      def check_format(dataset, recorded)
        if dataset.format == :text
          raise ConfigurationError, 'an evaluation dataset needs the answer expected to each example, which text records do not set apart; ' \
                                    'use the instruction or messages format'
        end
        return unless Dataset::BACKEND_FORMATS.key?(recorded.to_s.to_sym)
        return if recorded == dataset.format.to_s

        if recorded == 'text'
          raise ConfigurationError, 'the adapter was trained on text records, which set no expected answer apart, so it cannot be evaluated; ' \
                                    'evaluate an adapter trained on instruction or messages records'
        end

        raise ConfigurationError, "the adapter was trained on #{recorded} records, so it is evaluated on them, " \
                                  "but the evaluation dataset holds #{dataset.format} records"
      end

      # @api private
      def example(entry, scorer)
        expected = entry['expected']

        Example.new(
          number: entry['number'], total: entry['total'], prompt: entry['prompt'], expected: expected,
          fine_tuned: answer(entry['fine_tuned'], expected, scorer), baseline: answer(entry['baseline'], expected, scorer)
        )
      end

      # @api private
      def answer(generated, expected, scorer)
        text = generated['text']
        passed = scorer.call(expected, text)
        raise ConfigurationError, "scorer must return true or false, got #{passed.inspect}" unless [true, false].include?(passed)

        Answer.new(text: text, passed: passed, new_tokens: generated['new_tokens'], cut_off: generated['cut_off'])
      end
    end

    private

    def side
      :fine_tuned
    end

    def score
      examples.count { |example| yield(example).passed? }.fdiv(examples.size)
    end
  end
end
