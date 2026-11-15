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
        def load(path, base_model: nil)
          dir = File.expand_path(Arguments.path(path, 'path'))
          base_model = Arguments.model(base_model, 'base_model') if base_model
          metadata_file = File.join(dir, METADATA_FILE)
          peft_file = File.join(dir, PEFT_CONFIG_FILE)

          if File.file?(metadata_file)
            from_metadata(dir, parse_json_object(metadata_file), base_model)
          elsif File.file?(peft_file)
            from_peft_config(dir, parse_json_object(peft_file), base_model)
          else
            raise ModelLoadError, "#{dir} is not a LoRA adapter directory (no #{METADATA_FILE} or #{PEFT_CONFIG_FILE} found)"
          end
        end

        # @api private
        #
        # The file may come from anywhere; what is not an object would fail later as a TypeError, past the CLI's error handling.
        def parse_json_object(file)
          parsed = JSON.parse(read_limited(file))
          raise ModelLoadError, "#{file} does not hold a JSON object" unless parsed.is_a?(Hash)

          parsed
        rescue JSON::ParserError => e
          raise ModelLoadError, "failed to parse #{file}: #{e.message}"
        end

        private

        def from_metadata(dir, metadata, base_model)
          lora = metadata['lora'].is_a?(Hash) ? metadata['lora'] : {}
          new(
            path: dir,
            base_model: base_model || metadata['base_model'],
            rank: lora['rank'],
            alpha: lora['alpha'],
            dropout: lora['dropout'],
            target_modules: lora['target_modules'],
            metadata: metadata
          )
        end

        # Fallback for adapter directories produced by plain PEFT,
        # which have no rpeft_metadata.json.
        def from_peft_config(dir, config, base_model)
          new(
            path: dir,
            base_model: base_model || config['base_model_name_or_path'],
            rank: config['r'],
            alpha: config['lora_alpha'],
            dropout: config['lora_dropout'],
            target_modules: config['target_modules'],
            metadata: {}
          )
        end

        # The size is that of the file opened, and the read stops at the limit too, so one swapped or still growing
        # is not read whole either.
        def read_limited(file)
          content = File.open(file, 'rb') { |io| io.size > MAX_JSON_BYTES ? nil : (io.read(MAX_JSON_BYTES + 1) || +'') }
          if content.nil? || content.bytesize > MAX_JSON_BYTES
            raise ModelLoadError, "#{file} is larger than #{MAX_JSON_BYTES / 1024 / 1024} MB"
          end

          content.force_encoding(Encoding::UTF_8)
        end
      end

      def initialize(path:, base_model:, rank: nil, alpha: nil, dropout: nil, target_modules: nil, metadata: {})
        @path = File.expand_path(path)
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

      # Uploads the adapter to a Hugging Face Hub repository, private unless private: false, and returns its URL.
      def push_to_hub(repo_id, private: true)
        Hub.push(path, repo_id, private: private)
      end

      # Merges the learned update into the base model weights
      # (W = W0 + (alpha / r) B A) and returns the resulting standalone Model.
      # license: is written to the model card; a merged model is under its base model's license.
      def merge(output_dir: nil, license: nil)
        unless base_model
          raise MergeError, 'base model is unknown; pass base_model: to Adapter.load ' \
                            '(or --model to the CLI)'
        end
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
      def evaluate(dataset, scorer: nil, max_new_tokens: 256, limit: nil, device: :auto, &on_example)
        scorer = Evaluation.scorer(scorer)
        Evaluation.validate(max_new_tokens, limit)
        require_base_model
        config_file = File.join(path, PEFT_CONFIG_FILE)
        Evaluation.check_adapter_config(self.class.parse_json_object(config_file)) if File.file?(config_file)
        base_quantization = quantization
        evaluation_dataset = Dataset.coerce(dataset, limit: limit)

        begin
          Evaluation.check_format(evaluation_dataset, training_value('dataset_format'))
          examples = []
          RPEFT.backend.evaluate(
            'model' => base_model,
            'adapter_path' => path,
            'dataset_path' => evaluation_dataset.path,
            'dataset_format' => evaluation_dataset.backend_format,
            'max_new_tokens' => max_new_tokens,
            'limit' => limit,
            'device' => Device.resolve(device).to_s,
            'trust_remote_code' => false,
            'quantization' => base_quantization&.to_s
          ) do |entry|
            example = Evaluation.example(entry, scorer)
            examples << example
            on_example&.call(example)
          end

          Evaluation.new(examples: examples, quantization: base_quantization)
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
      def require_base_model
        return if base_model

        raise GenerationError, 'base model is unknown; pass base_model: to Adapter.load (or --model to the CLI)'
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
