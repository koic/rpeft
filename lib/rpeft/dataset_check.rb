# frozen_string_literal: true

require 'fileutils'
require 'json'
require 'tmpdir'

module RPEFT
  # What training's preprocessing would do with a dataset, found with the tokenizer alone: the records that would stop
  # training (errors), those it would drop (skipped), those it would train on though they are likely a mistake (warnings),
  # and the lengths of all it can read. Returned by LoRA.check_dataset.
  #
  # ok? means the dataset passes the preprocessing training runs on it, not that training succeeds: the model, its
  # memory, and the device are not checked. Warnings leave it true.
  class DatasetCheck
    # Where a finding is, as a line of the dataset file or, for records given as a Ruby Enumerable or a Dataset object,
    # as the record's number; neither for one about the whole dataset. message is written by RPEFT, never taken
    # from the dataset or from an exception. related is the location of the other record a warning is about.
    Finding = Struct.new(:line, :record, :kind, :message, :related, keyword_init: true) do
      def location
        return "line #{line}" if line

        "record #{record}" if record
      end
    end

    # How many errors, skipped records, and warnings of each kind are listed; the rest are only counted.
    LIMIT = 20

    # A warning by the backend's kind: its own kind, and its message about the other record.
    WARNINGS = {
      'duplicate' => ['duplicate', 'is the same example as %s'],
      'conflict' => ['conflict', 'has the same prompt as %s and another answer'],
      'leak' => ['leak', 'is the same example as %s of the evaluation dataset'],
      'leaked_prompt' => ['leak', 'has the prompt of %s of the evaluation dataset']
    }.freeze
    private_constant :WARNINGS
    # The kinds of warnings, in the order they are listed.
    WARNING_KINDS = %w(leak conflict duplicate).freeze

    attr_reader :format, :examples, :kept, :tokens, :errors, :error_count, :skipped, :skipped_count, :warnings, :warning_counts

    def initialize(format:, examples:, kept:, tokens:, errors:, error_count:, skipped:, skipped_count:, warnings: [], warning_counts: {})
      @format = format
      @examples = examples
      @kept = kept
      @tokens = tokens
      @errors = errors.freeze
      @error_count = error_count
      @skipped = skipped.freeze
      @skipped_count = skipped_count
      @warnings = warnings.freeze
      # How many there are of each kind, listed or not.
      @warning_counts = WARNING_KINDS.to_h { |kind| [kind, warning_counts.fetch(kind, 0)] }.freeze
    end

    def warning_count
      warning_counts.values.sum
    end

    def ok?
      error_count.zero?
    end

    class << self
      # @api private
      def run(model:, dataset:, eval_dataset:, max_length:, train_on_prompt:)
        input = Input.new(dataset)
        return input.report unless input.format

        evaluation = evaluation_input(eval_dataset) if eval_dataset
        # Text and instruction records may be used together, but have no form in which they could be the same.
        comparable = evaluation && evaluation.backend_format == input.backend_format

        result = RPEFT.backend.check_dataset(
          'model' => model,
          'dataset_path' => input.path,
          'dataset_format' => input.backend_format,
          'eval_dataset_path' => comparable ? evaluation.path : nil,
          'text_field' => 'text',
          'max_length' => max_length,
          'train_on_prompt' => train_on_prompt,
          'trust_remote_code' => false
        )
        input.report(result, evaluation)
      ensure
        input&.discard
        evaluation&.discard
      end

      private

      def evaluation_input(dataset)
        input = Input.new(dataset)
        return input if input.format

        input.discard
        raise DatasetError, "the evaluation dataset cannot be compared with: #{input.report.errors.map { |error| [error.location, error.message].compact.join(' ') }.first}"
      end
    end

    # @api private
    #
    # The dataset as training reads it, but going on past a bad record to collect it as an error. Ruby parses what it
    # parses in training, the first record and every instruction record, and Python every line of a text or messages
    # file, the first included, as their parsers accept different input. Records Ruby turns into a file of its own,
    # instruction records and those of an Enumerable, keep their place in the source by line or record number.
    class Input
      attr_reader :path, :format, :backend_format

      def initialize(dataset)
        @findings = []
        @dropped = 0
        @temporary_dir = nil
        prepared = false
        # Where each record of the file the backend reads came from, for a file RPEFT wrote; nil for the source itself.
        @sources = nil

        if dataset.is_a?(Dataset)
          from_dataset(dataset)
        elsif dataset.is_a?(Enumerable)
          from_records(dataset)
        else
          from_file(Dataset.source_file(Arguments.path(dataset, 'dataset')))
        end
        prepared = true
      ensure
        # An interrupt too must leave no copy of the dataset behind, and the caller has no Input to discard yet.
        discard unless prepared
      end

      def report(result = nil, evaluation = nil)
        errors = @findings + (result ? result['errors'].map { |entry| finding(entry, entry['kind'], entry['message']) } : [])
        skipped = result ? result['skipped'].map { |entry| finding(entry) } : []
        error_count = @findings.size + (result ? result['error_count'] : 0)
        records = @dropped + (result ? result['records'] : 0)
        kept = result ? result['kept'] : 0
        # Training stops when it has no example left to train on.
        if error_count.zero? && kept.zero?
          message = records.zero? ? 'holds no records' : 'has no example left to train on: every one is skipped'
          errors << Finding.new(kind: 'empty', message: message)
          error_count += 1
        end

        DatasetCheck.new(
          format: @format, examples: records, kept: kept, tokens: result && result['tokens']&.transform_keys(&:to_sym),
          errors: errors.sort_by { |error| [error.line || error.record || 0] }.first(LIMIT), error_count: error_count,
          skipped: skipped, skipped_count: result ? result['skipped_count'] : 0,
          warnings: result ? result['warnings'].map { |entry| warning(entry, evaluation) } : [], warning_counts: result ? result['warning_counts'] : {}
        )
      end

      # A place in the source by the backend's entry, which numbers the lines of the file it read.
      def locate(entry)
        @by_record && !@sources ? {record: entry['record']} : place(entry['line'])
      end

      def discard
        FileUtils.rm_rf(@temporary_dir) if @temporary_dir
        @temporary_dir = nil
      end

      private

      # Used as training uses it: already normalized, read in its own format.
      def from_dataset(dataset)
        @path = dataset.path
        @format = dataset.format
        @backend_format = dataset.backend_format
        @by_record = true
      end

      # What Dataset.from_records does to each record, going on past one it refuses.
      def from_records(records)
        written = File.join(temporary_dir, 'records.jsonl')
        @sources = []
        number = 0
        File.open(written, 'w') do |out|
          # Given a block, as in training: an Enumerable's each need not return an Enumerator without one.
          records.each do |record|
            number += 1
            line = serialize(record, number)
            next unless line

            out.puts line
            @sources << {record: number}
          end
        end
        @by_record = true
        from_file(written)
      end

      def serialize(record, number)
        unless record.is_a?(Hash)
          drop(record: number, kind: 'record', message: 'is not a Hash')
          return nil
        end

        JSON.generate(record)
      rescue JSON::GeneratorError, JSON::NestingError
        drop(record: number, kind: 'json', message: 'cannot be written as JSON')
        nil
      end

      def from_file(path)
        first = first_record(path)
        return unless first

        @format = Dataset.format_of(first[:record])
        unless @format
          drop(**place(first[:line]), kind: 'format',
                                      message: 'is in none of the formats: "text", "instruction" and "output", or "messages" with roles ' \
                                               'of system, user, or assistant and string contents')
          return
        end

        @backend_format = Dataset::BACKEND_FORMATS.fetch(@format)
        @path = @format == :instruction ? normalize(path) : path
      end

      # The first record decides the format, as in training; with none to decide it from, the check stops there.
      def first_record(path)
        File.foreach(path).with_index(1) do |line, number|
          next if Dataset.blank?(line)

          unless line.valid_encoding?
            drop(**place(number), kind: 'encoding', message: 'is not valid UTF-8, so the format cannot be told')
            return nil
          end

          return {line: number, record: JSON.parse(line)}
        rescue JSON::ParserError
          drop(**place(number), kind: 'json', message: 'is not valid JSON, so the format cannot be told')
          return nil
        end
        nil
      end

      # Instruction records are rendered by Ruby, as Dataset#normalize does in training.
      def normalize(path)
        normalized = File.join(temporary_dir, 'instructions.jsonl')
        sources = []
        File.open(normalized, 'w') do |out|
          File.foreach(path).with_index(1) do |line, number|
            next if Dataset.blank?(line)

            example = instruction_example(line, number)
            next unless example

            out.puts JSON.generate('prompt' => example[0], 'completion' => example[1])
            sources << place(number)
          end
        end
        @sources = sources
        normalized
      end

      def instruction_example(line, number)
        unless line.valid_encoding?
          drop(**place(number), kind: 'encoding', message: 'is not valid UTF-8')
          return nil
        end

        record = JSON.parse(line)
        example = record.is_a?(Hash) ? Dataset.instruction_example(record) : nil
        drop(**place(number), kind: 'field', message: 'lacks the "instruction" and "output" strings') unless example
        example
      rescue JSON::ParserError
        drop(**place(number), kind: 'json', message: 'is not valid JSON')
        nil
      end

      # The place of a line of the file being read: itself, or the record RPEFT wrote it from.
      def place(number)
        @sources ? @sources.fetch(number - 1) : {line: number}
      end

      def drop(kind:, message:, line: nil, record: nil)
        @dropped += 1
        @findings << Finding.new(line: line, record: record, kind: kind, message: message)
      end

      def finding(entry, kind = nil, message = nil)
        Finding.new(**locate(entry), kind: kind, message: message)
      end

      def warning(entry, evaluation)
        kind, message = WARNINGS.fetch(entry['kind'])
        related = Finding.new(**(kind == 'leak' ? evaluation : self).locate(entry['other'])).location
        Finding.new(**locate(entry), kind: kind, message: Kernel.format(message, related), related: related)
      end

      def temporary_dir
        @temporary_dir ||= Dir.mktmpdir('rpeft-check-')
      end
    end
  end
end
