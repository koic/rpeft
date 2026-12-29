# frozen_string_literal: true

require 'json'

module RPEFT
  module Ollama
    # The answers of a model as Ollama runs it to the examples of a dataset, each scored. Returned by Ollama.evaluate.
    class Evaluation
      include RPEFT::Evaluation::Comparing

      # An example: its number out of the total, the question as Ollama was asked it, a String or the messages of a chat,
      # the answer expected, and the one given, an RPEFT::Evaluation::Answer.
      Example = Struct.new(:number, :total, :prompt, :expected, :answer, keyword_init: true) do
        def to_h
          super.merge(answer: answer.to_h)
        end
      end

      attr_reader :examples

      # @api private
      #
      # The temperature the model is registered with, or nil where that is left to Ollama.
      attr_reader :temperature

      def initialize(examples:, temperature:, scorer: RPEFT::Evaluation::EXACT_MATCH)
        @examples = examples.freeze
        @scorer = scorer
        @temperature = temperature
      end

      # The share of examples answered as the scorer accepts, from 0.0 to 1.0.
      def score
        examples.count { |example| example.answer.passed? }.fdiv(size)
      end

      def size
        examples.size
      end

      # Whether the model is registered to draw its answers at random, by a temperature other than 0, rather than to give the
      # most likely one. The score may then differ from one evaluation to the next.
      def sampled?
        temperature.nil? || !temperature.zero?
      end

      private

      def side
        :answer
      end

      # @api private
      #
      # Asks the questions of a dataset, one after the other.
      class Run
        # The tag of a model in Ollama's cloud, which a local server hands the questions on for, also when it knows no such model.
        CLOUD_TAG = %r|:(?:[^/:]*-)?cloud\z|i
        # What the template of a model trained on instructions puts around one, as Dataset does.
        HEADING, ENDING = INSTRUCTION_TEMPLATE.split('{{ .Prompt }}')

        def initialize(name, dataset, scorer:, max_new_tokens:, limit:, client:)
          @name = name
          @dataset = dataset
          @scorer = scorer
          @max_new_tokens = max_new_tokens
          @limit = limit
          @client = client
        end

        def call(&on_example)
          records = Records.new(@dataset, @limit).to_a

          @client.open do
            model = show
            questions = records.map { |record| question(record, model['template']) }

            examples = records.zip(questions).each_with_index.map { |(record, question), index|
              Example.new(number: index + 1, total: records.size, **answer(record, question, index + 1)).tap { |example| on_example&.call(example) }
            }

            Evaluation.new(examples: examples, temperature: temperature(model['parameters']), scorer: @scorer)
          end
        end

        private

        def show
          refuse_cloud if @name.match?(CLOUD_TAG)

          model = @client.post('/api/show', {model: @name})
          # One of the cloud under a name of its own.
          refuse_cloud if model['remote_host'] || model['remote_model']

          model
        rescue Client::Refused => e
          raise ConfigurationError, "Ollama has no model named #{@name}; register it with export_to_ollama" if e.status == 404

          raise GenerationError, "Ollama could not tell how #{@name} is registered: #{e.message}"
        end

        def refuse_cloud
          raise ConfigurationError, "#{@name} runs in Ollama's cloud, where the questions of the dataset would be sent; evaluate a model that the server runs itself"
        end

        def temperature(parameters)
          value = parameters.to_s[/^\s*temperature\s+(\S+)\s*$/, 1]

          Float(value, exception: false) if value
        end

        # What is sent to ask a record as an application would, given how the model takes its prompts.
        def question(record, template)
          return chat(record, template) if @dataset.messages?

          case template
          when INSTRUCTION_TEMPLATE
            {prompt: record.prompt.delete_prefix(HEADING).delete_suffix(ENDING)}
          when TEMPLATES.fetch(:as_trained)
            {prompt: record.prompt}
          else
            raise ConfigurationError, "#{@name} is not registered to take instructions, so it cannot be evaluated on instruction records"
          end
        end

        # Ollama refuses no chat with a model that takes prompts, and has it answer something.
        def chat(record, template)
          raise ConfigurationError, "#{@name} is not registered to chat, so it cannot be evaluated on messages records" if TEMPLATES.value?(template)

          {messages: record.prompt}
        end

        # Nothing but the length is asked for: the rest is as the model is registered, as for an application that asks for
        # nothing. Ollama would cut a question too long for its context, and answer what is left without a word.
        def answer(record, question, number)
          body = {model: @name, **question, stream: false, truncate: false, options: {num_predict: @max_new_tokens}}
          reply = @client.post(@dataset.messages? ? '/api/chat' : '/api/generate', body)

          text = @dataset.messages? ? reply['message'].is_a?(Hash) && reply['message']['content'] : reply['response']
          raise GenerationError, "example #{number}: Ollama gave no answer" unless text.is_a?(String)

          generated = {'text' => text, 'new_tokens' => reply['eval_count'], 'cut_off' => reply['done_reason'] == 'length'}
          {prompt: question.values.first, expected: record.expected, answer: RPEFT::Evaluation.answer(generated, record.expected, @scorer)}
        rescue Client::Refused => e
          raise GenerationError, "example #{number}: #{e.message}"
        end
      end

      # @api private
      #
      # The questions of a dataset and the answers expected to them, checked as LoRA::Adapter#evaluate has them checked in
      # Python. What comes after the limit is not read.
      class Records
        Record = Struct.new(:prompt, :expected)

        def initialize(dataset, limit)
          @dataset = dataset
          @limit = limit
        end

        def to_a
          records = []

          File.foreach(@dataset.path, encoding: Encoding::UTF_8).with_index(1) do |line, lineno|
            next if Dataset.blank?(line)

            records << record(parse(line, lineno), records.size + 1)
            break if records.size == @limit
          end

          records
        rescue SystemCallError => e
          raise DatasetError, "dataset cannot be read: #{e.message}"
        end

        private

        def parse(line, lineno)
          raise DatasetError, "line #{lineno}: dataset is not valid UTF-8" unless line.valid_encoding?

          content = JSON.parse(line)
          return content if content.is_a?(Hash)

          raise DatasetError, "line #{lineno}: dataset line is not a JSON object"
        rescue JSON::ParserError
          raise DatasetError, "line #{lineno}: dataset is not JSONL"
        end

        def record(content, number)
          return Record.new(*content.values_at('prompt', 'completion')) unless @dataset.messages?

          messages = content['messages']
          check_transcript(messages, number)

          Record.new(messages[0..-2].map { |message| message.slice('role', 'content') }, messages.last['content'])
        end

        def check_transcript(messages, number)
          unless Messages.valid?(messages)
            raise DatasetError, "example #{number}: every message needs a role of system, user, or assistant and a string content"
          end

          unless messages.size > 1 && messages.last['role'] == 'assistant'
            raise DatasetError, "example #{number}: an evaluation transcript must end with the assistant's reply, after at least one other message"
          end

          # JSON lets one through, such as \ud800, which is no text and could not be sent.
          return if messages.all? { |message| message['content'].valid_encoding? }

          raise DatasetError, "example #{number} holds a lone surrogate, which is not text"
        end
      end
    end
  end
end
