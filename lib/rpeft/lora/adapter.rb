# frozen_string_literal: true

require 'fileutils'
require 'json'
require 'tmpdir'

module RPEFT
  module LoRA
    # A trained LoRA adapter directory: the learned B A matrices plus the configuration
    # and metadata needed to merge them back into the base model.
    class Adapter
      METADATA_FILE = 'rpeft_metadata.json'
      PEFT_CONFIG_FILE = 'adapter_config.json'
      # Where the backend keeps checkpoints while training; see python/rpeft_backend/_training.py.
      TRAINER_DIR = '.trainer'
      REPLACE_MARKERS = [METADATA_FILE, PEFT_CONFIG_FILE].freeze
      # Room for the history of a run of some ten million steps; a larger file would only be read into memory.
      MAX_JSON_BYTES = 256 * 1024 * 1024

      attr_reader :path, :base_model, :rank, :alpha, :dropout, :target_modules, :metadata

      class << self
        # path is an adapter directory, or the Hugging Face Hub id of one, "user/name", of which revision: picks a branch,
        # a tag, or a commit. A directory of that name wins; see HubAdapter for what is taken from the Hub and refused.
        def load(path, base_model: nil, revision: nil)
          path = Arguments.path(path, 'path')
          base_model = Arguments.model(base_model, 'base_model') if base_model
          unless revision.nil? || (revision.is_a?(String) && !revision.empty?)
            raise ConfigurationError, "revision must be a non-empty String, got #{revision.inspect}"
          end
          return HubAdapter.load(path, base_model: base_model, revision: revision) if HubAdapter.id?(path)
          raise ConfigurationError, "revision is for an adapter on the Hugging Face Hub, and #{path} is a local path" if revision

          load_directory(File.expand_path(path), base_model)
        end

        # @api private
        def load_directory(dir, base_model, **options)
          metadata_file = File.join(dir, METADATA_FILE)
          peft_file = File.join(dir, PEFT_CONFIG_FILE)

          if File.file?(metadata_file)
            from_metadata(dir, parse_json_object(metadata_file), base_model, **options)
          elsif File.file?(peft_file)
            from_peft_config(dir, parse_json_object(peft_file), base_model, **options)
          else
            raise ModelLoadError, "#{dir} is not a LoRA adapter directory (no #{METADATA_FILE} or #{PEFT_CONFIG_FILE} found)"
          end
        end

        # @api private
        #
        # The file may come from anywhere; what is not an object would fail later as a TypeError, past the CLI's error handling.
        def parse_json_object(file)
          # The size is that of the file opened, and the read stops at the limit too, so one swapped or still growing
          # is not read whole either.
          File.open(file, 'rb') { |io| parse_json(io, file) }
        end

        # @api private
        def parse_json(io, file)
          parsed = JSON.parse(read_limited(io, file))
          raise ModelLoadError, "#{file} does not hold a JSON object" unless parsed.is_a?(Hash)

          parsed
        rescue JSON::ParserError => e
          raise ModelLoadError, "failed to parse #{file}: #{e.message}"
        end

        private

        def from_metadata(dir, metadata, base_model, **options)
          lora = metadata['lora'].is_a?(Hash) ? metadata['lora'] : {}
          new(
            path: dir,
            base_model: base_model || metadata['base_model'],
            rank: lora['rank'],
            alpha: lora['alpha'],
            dropout: lora['dropout'],
            target_modules: lora['target_modules'],
            metadata: metadata,
            **options
          )
        end

        # Fallback for adapter directories produced by plain PEFT,
        # which have no rpeft_metadata.json.
        def from_peft_config(dir, config, base_model, **options)
          new(
            path: dir,
            base_model: base_model || config['base_model_name_or_path'],
            rank: config['r'],
            alpha: config['lora_alpha'],
            dropout: config['lora_dropout'],
            target_modules: config['target_modules'],
            metadata: {},
            **options
          )
        end

        def read_limited(io, file)
          content = io.size > MAX_JSON_BYTES ? nil : (io.read(MAX_JSON_BYTES + 1) || +'')
          if content.nil? || content.bytesize > MAX_JSON_BYTES
            raise ModelLoadError, "#{file} is larger than #{MAX_JSON_BYTES / 1024 / 1024} MB"
          end

          content.force_encoding(Encoding::UTF_8)
        end
      end

      def initialize(path:, base_model:, rank: nil, alpha: nil, dropout: nil, target_modules: nil, metadata: {}, base_from_hub: false)
        @path = File.expand_path(path)
        @base_from_hub = base_from_hub
        @base_model = base_model
        @rank = rank
        @alpha = alpha
        @dropout = dropout
        @target_modules = target_modules
        @metadata = metadata.freeze
      end

      def save(dest)
        @path = Directory.move(@path, Arguments.path(dest, 'dest'), replace_markers: REPLACE_MARKERS)
        self
      end

      # What the metadata of the two records otherwise of where they come from, such as the base model, the settings, and the
      # data: a Hash of the names in the metadata to Arrays of the value for the earlier adapter and the one for this one.
      # nil also stands for what an adapter does not record, such as one from plain PEFT, so both may be nil where one
      # records that there is none.
      def differences(earlier)
        raise ConfigurationError, "earlier must be an RPEFT::LoRA::Adapter, got #{earlier.class}" unless earlier.is_a?(Adapter)

        Provenance.differences(earlier, self)
      end

      # Uploads the adapter to a Hugging Face Hub repository, private unless private: false, and returns its URL.
      # provenance: true uploads what the adapter records of its datasets, the runs before, and its scores as well.
      def push_to_hub(repo_id, private: true, provenance: false)
        Hub.push(path, repo_id, private: private, provenance: provenance)
      end

      # Goes on training from this adapter and returns a new one; this one stays as it is. It takes the options of LoRA.train
      # that are about the run. Those about the adapter, such as rank: and quantization:, stay as they were, and so does the
      # base model. The learning rate starts anew. A block is called with a Progress, as by LoRA.train.
      def train(dataset:, eval_dataset: nil, epochs: 3, batch_size: 4, learning_rate: 2e-4, max_length: 512, train_on_prompt: false, output_dir: nil, device: :auto, checkpoints: false, resume: false, early_stopping_patience: nil, eval_split: nil, gradient_accumulation_steps: 1, gradient_checkpointing: nil, seed: 42, provenance: false, &on_progress)
        require_base_model(ConfigurationError)
        raise ModelLoadError, "#{path} holds no #{PEFT_CONFIG_FILE}" unless File.file?(File.join(path, PEFT_CONFIG_FILE))

        HubAdapter.check_config(path, path)
        LoRA.continue(
          self,
          dataset: dataset, eval_dataset: eval_dataset, epochs: epochs, batch_size: batch_size, learning_rate: learning_rate, max_length: max_length,
          train_on_prompt: train_on_prompt, output_dir: output_dir, device: device, checkpoints: checkpoints, resume: resume,
          early_stopping_patience: early_stopping_patience, eval_split: eval_split, gradient_accumulation_steps: gradient_accumulation_steps,
          gradient_checkpointing: gradient_checkpointing, seed: seed, provenance: provenance, on_progress: on_progress
        )
      end

      # Merges the learned update into the base model weights
      # (W = W0 + (alpha / r) B A) and returns the resulting standalone Model.
      # license: is written to the model card; a merged model is under its base model's license.
      def merge(output_dir: nil, license: nil)
        unless base_model
          raise MergeError, 'base model is unknown; pass base_model: to Adapter.load ' \
                            '(or --model to the CLI)'
        end

        refuse_local_base_from_hub
        unless license.nil? || (license.is_a?(String) && license.match?(/\A[\w.+-]+\z/))
          raise ConfigurationError, "license must be a license identifier such as \"apache-2.0\", got #{license.inspect}"
        end

        output_dir = Arguments.path(output_dir, 'output_dir') if output_dir
        empty_dir = output_dir && File.directory?(output_dir) && Dir.empty?(output_dir)
        fresh = output_dir.nil? || !File.exist?(output_dir) || empty_dir
        merged_dir = output_dir ? Directory.prepare(output_dir, markers: Model::REPLACE_MARKERS) : Dir.mktmpdir('rpeft-merged-')
        prepared = File.stat(merged_dir)
        result = RPEFT.backend.merge_lora(
          'adapter_path' => path,
          'output_dir' => merged_dir,
          'base_model' => base_model,
          # Tells the backend whether a chat template's end-of-turn token was trained for, where the adapter
          # itself does not show it. Adapters from plain PEFT have no such record.
          'dataset_format' => training_value('dataset_format')
        )

        model_dir = result['model_path'] || merged_dir
        merged_base_model = result['base_model'] || base_model
        FileUtils.mkdir_p(model_dir)
        Model.write_metadata(model_dir, base_model: merged_base_model, dataset_format: training_value('dataset_format'))
        Model.write_model_card(model_dir, base_model: merged_base_model, license: license)

        merged = Model.new(path: model_dir, base_model: merged_base_model)
      ensure
        # A partial merge has weights but no marker, which would make Directory.prepare refuse the retry.
        # Only what this merge created is removed; a model merged there before keeps its marker.
        discard_partial_merge(merged_dir, prepared, keep_dir: empty_dir) if prepared && fresh && !merged
      end

      # Generates with the adapter applied on top of the base model, without merging.
      # Useful for verifying an adapter before producing a merged model. A block is given the text as by Model#generate.
      def generate(prompt, max_new_tokens: 64, device: :auto, temperature: nil, top_p: nil, seed: nil, &on_text)
        require_base_model

        Generation.run(
          model: base_model,
          prompt: prompt,
          adapter_path: path,
          quantization: quantization,
          max_new_tokens: max_new_tokens,
          device: device,
          temperature: temperature,
          top_p: top_p,
          seed: seed,
          &on_text
        )
      end

      # Answers each example of an evaluation dataset with the adapter, and with it disabled, which is its base model,
      # and scores both answers against the one the example expects; see Evaluation. The examples are asked in the
      # format the adapter was trained on, instruction or messages, and decoded as #generate does, without sampling.
      # scorer: takes the expected and the actual answer and returns true or false; it defaults to an exact match,
      # whitespace around aside.
      # A block, if given, is called with each Evaluation::Example as it is done; an exception it raises ends
      # the evaluation and is raised from here, as Ctrl-C does at the next example.
      # record: true adds the scores to rpeft_metadata.json in the adapter's directory, under "evaluations", with what they were
      # measured on. Do not train into that directory meanwhile. The file name and SHA-256 digest of the dataset are added only
      # with provenance: true too, as they go wherever the directory does.
      def evaluate(dataset, scorer: nil, max_new_tokens: 256, limit: nil, device: :auto, record: false, provenance: false, &on_example)
        {record: record, provenance: provenance}.each do |name, value|
          raise ConfigurationError, "#{name} must be true or false, got #{value.inspect}" unless [true, false].include?(value)
        end
        raise ConfigurationError, 'provenance: true is of what record: true adds, so give both' if provenance && !record

        custom = !scorer.nil?
        scorer = Evaluation.scorer(scorer)
        Evaluation.validate(max_new_tokens, limit)
        require_base_model
        config_file = File.join(path, PEFT_CONFIG_FILE)
        Evaluation.check_adapter_config(self.class.parse_json_object(config_file)) if File.file?(config_file)
        base_quantization = quantization
        evaluation_record = EvaluationRecord.new(path) if record
        evaluation_dataset = Dataset.coerce(dataset, limit: limit)

        begin
          Evaluation.check_format(evaluation_dataset, training_value('dataset_format'))
          examples = []
          sha256 = evaluation_dataset.sha256 if provenance
          result = RPEFT.backend.evaluate(
            'model' => base_model,
            'adapter_path' => path,
            'dataset_path' => evaluation_dataset.path,
            'dataset_format' => evaluation_dataset.backend_format,
            'max_new_tokens' => max_new_tokens,
            'limit' => limit,
            'device' => Device.resolve(device).to_s,
            'trust_remote_code' => false,
            'quantization' => base_quantization&.to_s
          ) { |entry|
            example = Evaluation.example(entry, scorer)
            examples << example
            on_example&.call(example)
          }

          evaluation = Evaluation.new(examples: examples, quantization: base_quantization, scorer: scorer)
          if record
            @metadata = evaluation_record.add(
              {
                'evaluated_at' => Time.now.iso8601,
                'rpeft_version' => VERSION,
                # A directory is not named, as the adapter may be handed over.
                'base_model' => (base_model if Arguments.hub_id?(base_model)),
                'base_model_revision' => result['base_model_revision'],
                **(provenance ? {'dataset' => evaluation_dataset.name} : {}),
                **(provenance && evaluation_dataset.sha256?(sha256) ? {'dataset_sha256' => sha256} : {}),
                'examples' => evaluation.size,
                'passed' => examples.count { |example| example.fine_tuned.passed? },
                'baseline_passed' => examples.count { |example| example.baseline.passed? },
                'scorer' => custom ? 'custom' : 'exact match',
                'max_new_tokens' => max_new_tokens,
                'limit' => limit
              }
            ).freeze
          end
          evaluation
        ensure
          evaluation_dataset.discard unless evaluation_dataset.equal?(dataset)
        end
      end

      # Loads the base model with the adapter applied on top, once for many generations; see Model#open. The base model
      # is loaded as the adapter was trained, in 4-bit included.
      def open(device: :auto, &block)
        require_base_model

        LoadedModel.open(
          Generation.loading_for(model: base_model, device: Device.validate(device), adapter_path: path, quantization: quantization),
          &block
        )
      end

      # Continues a chat transcript with the adapter applied on top of the base model. A block is given the reply as by
      # Model#generate.
      def chat(messages, max_new_tokens: 64, device: :auto, temperature: nil, top_p: nil, seed: nil, &on_text)
        require_base_model

        Generation.run(
          model: base_model,
          messages: messages,
          adapter_path: path,
          quantization: quantization,
          max_new_tokens: max_new_tokens,
          device: device,
          temperature: temperature,
          top_p: top_p,
          seed: seed,
          &on_text
        )
      end

      # @api private
      #
      # Raises unless the quantization the metadata records is one RPEFT knows.
      def check_quantization
        quantization
        nil
      end

      # @api private
      def trained_quantization
        quantization
      end

      # @api private
      #
      # Raises unless this adapter can go on with records of this format. A transcript is rendered with the chat template
      # and the others are not, and the format recorded decides how the adapter is asked and how merging ends a turn.
      def refuse_format(format)
        recorded = training_value('dataset_format').to_s.to_sym
        return if !Dataset::BACKEND_FORMATS.key?(recorded) || Dataset.comparable?(format, recorded)

        raise ConfigurationError, "the adapter was trained on #{recorded} records, so it cannot go on with #{format} records"
      end

      private

      # A base model trained in 4-bit is loaded the same way to generate with its adapter: in 16-bit, a model
      # chosen to fit the device only quantized may not fit at all. Adapters from plain PEFT have no such record.
      # Checked before the backend sees it, like a value the caller gives.
      def quantization
        value = training_value('quantization')
        return nil if value.nil?

        # Compared as text: read from JSON it is a String, while metadata built in Ruby may hold the Symbol.
        type = Quantization::TYPES.find { |known| known.to_s == value.to_s }
        return type if type

        raise ModelLoadError, "the adapter metadata of #{path} records an unknown quantization: #{value.inspect}"
      end

      # The metadata may come from anywhere, so a value is read only through the shapes RPEFT writes.
      def training_value(key)
        training = metadata.is_a?(Hash) ? metadata['training'] : nil
        training.is_a?(Hash) ? training[key] : nil
      end

      # An adapter is a delta against specific base weights, so it cannot be applied without knowing which model it belongs to.
      def require_base_model(error = GenerationError)
        return refuse_local_base_from_hub if base_model

        raise error, 'base model is unknown; pass base_model: to Adapter.load (or --model to the CLI)'
      end

      # An adapter from the Hub names its base model on the Hub. Transformers would take a directory of that name instead,
      # and the working directory may have changed since the adapter was loaded.
      def refuse_local_base_from_hub
        return unless @base_from_hub && File.directory?(base_model)

        raise ModelLoadError, "the adapter names the base model #{base_model} on the Hugging Face Hub, but a directory of that name " \
                              'is here; pass base_model: to Adapter.load (or --model to the CLI) to use one or the other'
      end

      # Only the directory the merge was given is cleaned: another one may have taken its place meanwhile, whose files
      # are not the merge's. A directory that is gone, or cannot be cleaned, must not hide why the merge ended.
      def discard_partial_merge(dir, prepared, keep_dir:)
        current = File.stat(dir)
        return unless current.dev == prepared.dev && current.ino == prepared.ino

        if keep_dir
          Dir.children(dir).each do |child|
            FileUtils.rm_rf(File.join(dir, child))
          end
        else
          FileUtils.rm_rf(dir)
        end
      rescue SystemCallError
        nil
      end
    end
  end
end
