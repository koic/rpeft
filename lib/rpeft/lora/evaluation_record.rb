# frozen_string_literal: true

require 'json'
require 'securerandom'

module RPEFT
  module LoRA
    # @api private
    #
    # Adds an evaluation to the metadata of the adapter evaluated. Made before the evaluation, so that what would keep it
    # from being recorded is found before a model loads, and so that an adapter that another training has put in its place
    # meanwhile is not given the scores of the former one.
    class EvaluationRecord
      KEY = 'evaluations'
      WEIGHTS = %w(adapter_model.safetensors adapter_model.bin).freeze

      def initialize(dir)
        @dir = dir
        @file = File.join(dir, Adapter::METADATA_FILE)
        raise ConfigurationError, "#{shown(dir)} cannot be written to, so the evaluation cannot be recorded in it" unless File.writable?(dir)

        @evaluated = locked { identity(read.first) }
      end

      # Returns the metadata with the entry.
      def add(entry)
        locked do
          metadata, mode = read
          raise ConfigurationError, "#{shown(@dir)} holds another adapter than the one evaluated; nothing was recorded" unless identity(metadata) == @evaluated

          metadata = metadata.merge(KEY => [*metadata[KEY], entry])
          replace("#{JSON.pretty_generate(metadata)}\n", mode)
          metadata
        end
      end

      private

      # Two evaluations that end together would otherwise lose one of the entries.
      def locked
        File.open(@dir) do |dir|
          dir.flock(File::LOCK_EX)
          yield
        end
      rescue SystemCallError => e
        raise ConfigurationError, "the evaluation cannot be recorded in #{shown(@dir)}: #{shown(e.message)}"
      end

      # Through a link this would leave a regular copy of a file of another place here, which an upload would publish.
      def read
        unless File.lstat(@file).file?
          raise ConfigurationError, "#{shown(@file)} is not a regular file, so the evaluation cannot be recorded in it"
        end

        # Replacing it would get past its being read-only.
        raise ConfigurationError, "#{shown(@file)} cannot be written to, so the evaluation cannot be recorded in it" unless File.writable?(@file)

        File.open(@file, File::RDONLY | File::NOFOLLOW) do |io|
          stat = io.stat
          raise ConfigurationError, "#{shown(@file)} is a hard link that may share another file's contents, so the evaluation cannot be recorded in it" if stat.nlink > 1

          metadata = Adapter.parse_json(io, @file)
          raise ConfigurationError, "#{shown(@file)} holds #{KEY} that are not an Array, so the evaluation cannot be recorded in it" unless [Array, NilClass].include?(metadata[KEY].class)

          [metadata, stat.mode & 0o777]
        end
      rescue Errno::ENOENT
        raise ConfigurationError, "#{shown(@dir)} holds no #{Adapter::METADATA_FILE}, which RPEFT writes as it trains an adapter, so the evaluation cannot be recorded in it"
      end

      def identity(metadata)
        config = File.join(@dir, Adapter::PEFT_CONFIG_FILE)
        weights = WEIGHTS.map { |name|
          file = File.join(@dir, name)
          File.stat(file).then { |stat| [stat.dev, stat.ino, stat.size, stat.mtime] } if File.file?(file)
        }

        [metadata.except(KEY), (File.binread(config) if File.file?(config)), weights]
      end

      # Hidden until it is whole, as an upload leaves hidden files out.
      def replace(content, mode)
        written = File.join(@dir, ".#{Adapter::METADATA_FILE}.#{SecureRandom.hex(8)}")

        begin
          File.open(written, File::WRONLY | File::CREAT | File::EXCL, 0o600) do |io|
            io.write(content)
            io.chmod(mode)
          end
          File.rename(written, @file)
        ensure
          FileUtils.rm_f(written)
        end
      end

      def shown(text)
        Evaluation::Saved.one_line(text)
      end
    end
  end
end
