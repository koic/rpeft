# frozen_string_literal: true

require 'digest'
require 'fileutils'
require 'json'
require 'tmpdir'

module RPEFT
  # A training dataset. `Dataset.coerce` turns any value accepted by the `dataset:` keyword
  # (a path String, a Pathname, an Enumerable of record Hashes, or a Dataset) into a validated Dataset.
  #
  # Three JSONL line formats are accepted and detected from the first line: `{"text": ...}` is
  # passed through as is, `{"instruction": ..., "input": ..., "output": ...}` is rendered into
  # a prompt and its completion, and `{"messages": [{"role": ..., "content": ...}, ...]}` is passed through
  # for the backend to render with the tokenizer's chat template.
  class Dataset
    BACKEND_FORMATS = {text: 'text', instruction: 'completion', messages: 'messages'}.freeze

    # limit: keeps the first that many records and reads no further, where RPEFT reads them; the backend reads
    # a file it is given as is only that far too, when told the same limit.
    def self.coerce(value, limit: nil)
      return value if value.is_a?(Dataset)
      return from_records(value, limit: limit) if value.is_a?(Enumerable)

      new(Arguments.path(value, 'dataset'), limit: limit)
    end

    # Builds a dataset from Ruby records (Hashes in any of the three formats, Symbol keys included)
    # by writing them to a temporary JSONL file, so in-memory data needs no intermediate file of its own.
    def self.from_records(records, limit: nil)
      dir = Dir.mktmpdir('rpeft-dataset-')
      path = File.join(dir, 'records.jsonl')
      written = 0

      File.open(path, 'w') do |out|
        records.each do |record|
          raise DatasetError, "each dataset record must be a Hash, got #{record.class}" unless record.is_a?(Hash)

          out.puts JSON.generate(record)
          written += 1
          break if limit && written >= limit
        end
      end
      raise DatasetError, 'dataset is empty: no records were given' if written.zero?

      dataset = new(path, name: nil, temporary_dir: dir, limit: limit)
    ensure
      # Until the dataset exists nothing else can remove the copy, so an interrupt must not leave it behind either.
      FileUtils.rm_rf(dir) if dir && !dataset
    end

    # @api private
    #
    # Whether a line holds nothing but whitespace. A line not in UTF-8 holds something, which is then reported as such
    # rather than failing inside String#strip. Shared with the dataset check.
    def self.blank?(line)
      line.valid_encoding? && line.strip.empty?
    end

    # @api private
    #
    # The format a record is in, :text, :instruction, or :messages, or nil when it is in none of them, judged as
    # training judges a dataset's first record. Shared with the dataset check.
    def self.format_of(record)
      return nil unless record.is_a?(Hash)
      return :text if record.key?('text')
      return :instruction if record.key?('instruction') && record.key?('output')

      :messages if record.key?('messages') && Messages.valid?(record['messages'])
    end

    # @api private
    #
    # The prompt and completion an instruction record trains on, or nil when it lacks the strings they need.
    # Shared with the dataset check.
    def self.instruction_example(record)
      instruction = record['instruction']
      output = record['output']
      return nil if !instruction.is_a?(String) || instruction.empty? || !output.is_a?(String)

      input = record['input']
      prompt = "### Instruction:\n#{instruction}\n"
      prompt << "\n### Input:\n#{input}\n" if input && !input.to_s.empty?
      prompt << "\n### Response:\n"

      [prompt, output]
    end

    # @api private
    #
    # The expanded path of a dataset file that exists and can be read. Shared with the dataset check.
    def self.source_file(source)
      path = File.expand_path(source)
      raise DatasetError, "dataset file not found: #{path}" unless File.file?(path)

      File.open(path, &:close)
      path
    rescue SystemCallError => e
      raise DatasetError, "dataset file cannot be read: #{path} (#{e.class.new.message})"
    end

    # @api private
    #
    # Whether a loss on a dataset of one format tells about a model trained on the other: a chat transcript
    # is rendered with the chat template and plain text is not. Shared with the CLI's dry run.
    def self.comparable?(format, other)
      (format == :messages) == (other == :messages)
    end

    # @api private
    #
    # Whether eval_split: is a share a dataset can be split by. Shared with the CLI's dry run.
    def self.validate_split(share)
      return if share.nil? || (share.is_a?(Float) && share.positive? && share < 1)

      raise ConfigurationError, "eval_split must be a Float between 0.0 and 1.0, both excluded, got #{share.inspect}"
    end

    # @api private
    #
    # How many of this many examples eval_split: leaves to train on and how many it holds out, as the backend splits them.
    def self.split_sizes(examples, share)
      held = (share * examples).ceil

      [examples - held, held]
    end

    # name is the file name the dataset came from, recorded in the adapter metadata;
    # nil for in-memory records, which have no file of their own.
    attr_reader :path, :format, :name

    def initialize(source, name: File.basename(source.to_s), temporary_dir: nil, limit: nil)
      @name = name
      @limit = limit
      @temporary_dirs = [temporary_dir].compact
      source_path = self.class.source_file(source)
      @format = detect_format(source_path)
      @path = @format == :instruction ? normalize(source_path) : source_path
    end

    # @api private
    #
    # The same dataset over a copy of the file the backend reads, which is not normalized again.
    def copy_to(dir)
      copied = File.join(dir, File.basename(path))
      FileUtils.cp(path, copied)
      dup.relocated(copied)
    end

    # @api private
    #
    # The SHA-256 of the file as it was given, or of the JSONL made of records from Ruby. The backend reads a text or
    # messages file itself, at every run, so theirs is taken anew for each; that of an instruction file belongs to the copy
    # made of it, which stays as it is, but for what comes after the limit, which is read only here.
    def sha256
      return Digest::SHA256.file(path).hexdigest unless @digest

      @sha256 ||= File.open(@source_path) { |source|
        # The rest of another file would make a digest of neither.
        raise DatasetError, "dataset file has changed since it was read: #{@source_path}" unless version(source) == @version

        # A copy, as #copy_to shares the digest, and a read may be interrupted.
        digest = @digest.dup
        source.seek(@digested)
        while (block = source.read(1024 * 1024))
          digest << block
        end
        digest.hexdigest
      }
    rescue SystemCallError => e
      raise DatasetError, "dataset file cannot be read: #{path} (#{e.class.new.message})"
    end

    # @api private
    #
    # Whether this is still the digest, as the backend reads a text or messages file on its own, after the digest was taken.
    def sha256?(digest)
      sha256 == digest
    rescue DatasetError
      false
    end

    # Removes the temporary copies this dataset wrote for the backend. The source file is left alone.
    def discard
      @temporary_dirs.each do |dir|
        FileUtils.rm_rf(dir)
      end
      @temporary_dirs.clear
    end

    # The format the backend sees. Instruction datasets are normalized to prompt and completion pairs here,
    # which keeps the boundary the backend needs to train on the completion alone.
    def backend_format
      BACKEND_FORMATS.fetch(format)
    end

    def messages?
      format == :messages
    end

    protected

    # Whoever made the copy removes it.
    def relocated(path)
      @path = path
      @temporary_dirs = []
      self
    end

    private

    def detect_format(path)
      record = first_record(path)
      format = self.class.format_of(record)
      return format if format

      validate_messages(record['messages'], path) if record.is_a?(Hash) && record.key?('messages')
      raise DatasetError, "each dataset line must be a JSON object with a \"text\" key, \"instruction\"/\"output\" keys, or a \"messages\" key: #{path}"
    end

    def validate_messages(messages, path)
      return if Messages.valid?(messages)

      raise DatasetError, "\"messages\" must be a non-empty array of objects with a \"role\" of system, user, or assistant and a \"content\" string: #{path}"
    end

    def first_record(path)
      line, lineno = File.foreach(path).with_index(1).find { |l, _| !self.class.blank?(l) }
      raise DatasetError, "dataset is empty: #{path}" unless line
      raise DatasetError, "line #{lineno}: dataset is not valid UTF-8: #{path}" unless line.valid_encoding?

      parse_line(line, path)
    end

    def parse_line(line, path)
      JSON.parse(line)
    rescue JSON::ParserError => e
      raise DatasetError, "dataset is not JSONL (#{e.message}): #{path}"
    end

    # Rewrites an instruction dataset into prompt and completion JSONL in a temporary directory,
    # so the backend needs no knowledge of the instruction template.
    def normalize(source_path)
      dir = Dir.mktmpdir('rpeft-dataset-')
      @temporary_dirs << dir
      normalized = File.join(dir, File.basename(source_path))
      @digest = Digest::SHA256.new
      @source_path = source_path

      File.open(source_path) do |source|
        File.open(normalized, 'w') do |out|
          write_examples(source, out, source_path)
        end
        # A file read whole is what it was then, whatever is added to it later.
        source.eof? ? @sha256 = @digest.hexdigest : @digested = source.pos
        @version = version(source)
      end

      completed = true
      normalized
    ensure
      discard unless completed
    end

    def version(file)
      stat = file.stat
      [stat.dev, stat.ino, stat.size, stat.mtime]
    end

    def write_examples(source, out, source_path)
      written = 0
      source.each_line.with_index(1) do |line, lineno|
        @digest << line
        next if self.class.blank?(line)
        raise DatasetError, "line #{lineno}: dataset is not valid UTF-8: #{source_path}" unless line.valid_encoding?

        record = parse_line(line, source_path)
        prompt, completion = render_instruction(record, lineno, source_path)

        out.puts JSON.generate('prompt' => prompt, 'completion' => completion)
        written += 1
        break if @limit && written >= @limit
      end
    end

    def render_instruction(record, lineno, source_path)
      example = record.is_a?(Hash) ? self.class.instruction_example(record) : nil
      return example if example

      raise DatasetError, "line #{lineno}: instruction format requires \"instruction\" and \"output\" strings: #{source_path}"
    end
  end
end
