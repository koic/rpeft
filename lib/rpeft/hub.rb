# frozen_string_literal: true

require 'find'
require 'json'

module RPEFT
  # Uploads an adapter or a merged model directory to the Hugging Face Hub.
  #
  # An upload publishes whatever the directory holds, so the directory is checked first, and the repository
  # is private unless the caller says otherwise. The token never passes through RPEFT: the backend leaves it
  # to huggingface_hub, which reads HF_TOKEN or the token `hf auth login` saved.
  module Hub
    REPO_ID = %r|\A[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*\z|
    # What a Transformers model directory and a PEFT adapter directory each have.
    MARKERS = ['config.json', LoRA::Adapter::PEFT_CONFIG_FILE].freeze
    # Files that record the base model a directory was made from, with the key that holds it.
    BASE_MODEL_RECORDS = {
      Model::METADATA_FILE => 'base_model',
      LoRA::Adapter::PEFT_CONFIG_FILE => 'base_model_name_or_path'
    }.freeze
    # What an adapter records of its data. It is of use to those who know the data, and may tell others whose it is, or that
    # a file they have was used.
    TRAINING_PROVENANCE = LoRA::Provenance::DATA_KEYS

    class << self
      # Returns the URL of the repository. Unless provenance: is true, what the metadata records of the datasets, the runs
      # before, and the scores is left out of what is uploaded.
      def push(dir, repo_id, private: true, provenance: false)
        unless repo_id.is_a?(String) && repo_id.match?(REPO_ID)
          raise ConfigurationError, "repo must be a Hub repository id such as \"user/name\", got #{repo_id.inspect}"
        end
        raise ConfigurationError, "private must be true or false, got #{private.inspect}" unless [true, false].include?(private)
        raise ConfigurationError, "provenance must be true or false, got #{provenance.inspect}" unless [true, false].include?(provenance)

        dir = directory(dir)
        refuse_unsafe_entries(dir)
        refuse_local_base_model(dir)

        upload = lambda do |path|
          RPEFT.backend.push_to_hub('path' => path, 'repo_id' => repo_id, 'private' => private).fetch('url')
        end
        provenance ? upload.call(dir) : without_provenance(dir, &upload)
      end

      private

      # Everything in the directory is uploaded, so a mistyped path, such as the project directory in place of
      # the model's, would publish whatever lies there. Only a directory that is a model or an adapter is taken.
      def directory(value)
        dir = Arguments.path(value, 'path')
        raise ConfigurationError, "nothing to push: #{dir} is not a local directory" unless File.directory?(dir)

        dir = File.expand_path(dir)
        return dir if MARKERS.any? { |marker| File.file?(File.join(dir, marker)) }

        raise ConfigurationError, "#{dir} is neither a model nor an adapter directory (no #{MARKERS.join(' or ')})"
      end

      # The upload reads through whatever a name leads to, so a link, or a hard link, could carry a file from
      # outside the directory, such as a credential, into a public repository. Hidden entries are skipped,
      # as the upload leaves them out. The check runs once and the upload reads the directory again, so it
      # covers a directory no one else writes to meanwhile, as GGUF.export's does.
      def refuse_unsafe_entries(dir)
        # The directory itself may be reached through a link, which Find would not enter.
        root = File.realpath(dir)
        Find.find(root) do |path|
          next if path == root

          name = path.delete_prefix("#{root}/")
          Find.prune if File.basename(path).start_with?('.')
          # The Hub client prints file names in its progress bars as they are, where control characters would
          # reach the terminal.
          if name.match?(/[[:cntrl:]]/)
            raise ConfigurationError, "#{dir} holds #{name.inspect}, a name with control characters, which the upload would print"
          end

          stat = File.lstat(path)
          raise ConfigurationError, "#{dir} holds #{name}, a link, whose target the upload would publish" if stat.symlink?
          raise ConfigurationError, "#{dir} holds #{name}, which is not a regular file" unless stat.file? || stat.directory?
          raise ConfigurationError, "#{dir} holds #{name}, a hard link that may share another file's contents" if stat.file? && stat.nlink > 1
          # What a dataset is kept in, and the answers of an evaluation, which repeat one. No part of a model is.
          raise ConfigurationError, "#{dir} holds #{name}, whose examples the upload would publish; move it out of the directory" if name.match?(/\.jsonl\z/i)
        end
      end

      # Yields dir, or a copy of what is uploaded of it without the provenance.
      def without_provenance(dir)
        root = File.realpath(dir)
        files = visible_files(root)
        named = files.filter_map { |name|
          next unless File.basename(name) == Model::METADATA_FILE

          metadata = JSON.parse(File.read(File.join(root, name)))
          published = public_metadata(metadata)
          [name, published] if published != metadata
        }.to_h
        return yield(dir) if named.empty?

        Directory.staging('rpeft-upload-', Dir.tmpdir) do |copy|
          files.each do |name|
            FileUtils.mkdir_p(File.dirname(File.join(copy, name)))
            if named.key?(name)
              File.write(File.join(copy, name), "#{JSON.pretty_generate(named[name])}\n")
            else
              FileUtils.copy_file(File.join(root, name), File.join(copy, name))
            end
          end
          # As where names that differ in case alone are one.
          raise ConfigurationError, "#{dir} holds names that the disk of #{Dir.tmpdir} takes for the same; rename them" unless visible_files(copy).sort == files.sort

          yield copy
        end
      end

      def public_metadata(metadata)
        return metadata unless metadata.is_a?(Hash)

        metadata = metadata.except(LoRA::EvaluationRecord::KEY)
        return metadata unless metadata['training'].is_a?(Hash)

        training = metadata['training'].except(*TRAINING_PROVENANCE)
        # Unknown rather than absent, which would say that there were none.
        training['earlier_runs'] = nil if training.key?('earlier_runs') && training['earlier_runs'] != []
        metadata.merge('training' => training)
      end

      def visible_files(root)
        Find.find(root).filter_map { |path|
          next if path == root

          Find.prune if File.basename(path).start_with?('.')
          path.delete_prefix("#{root}/") if File.file?(path)
        }
      end

      # A base model given as a local path is recorded as that path, which names nothing on the Hub and
      # tells where things are on this machine, user name included. Every record the upload includes is read,
      # at any depth: PEFT saves an adapter other than the default one in a directory of its own.
      def refuse_local_base_model(dir)
        # The directory itself may be reached through a link, which Find would not enter.
        root = File.realpath(dir)
        Find.find(root) do |path|
          Find.prune if path != root && File.basename(path).start_with?('.')
          key = BASE_MODEL_RECORDS[File.basename(path)]
          next unless key && File.file?(path)

          name = path.delete_prefix("#{root}/")
          record = JSON.parse(File.read(path))
          base_model = record[key] if record.is_a?(Hash)
          next if base_model.nil? || Arguments.hub_id?(base_model)

          raise ConfigurationError, "#{name} records the local base model path #{base_model.inspect}, which the upload would publish; " \
                                    'train from a Hub model id, or edit the file before pushing'
        rescue JSON::ParserError => e
          raise ConfigurationError, "#{path} is not valid JSON: #{e.message}"
        end
      end
    end
  end
end
