# frozen_string_literal: true

require 'fileutils'
require 'json'
require 'time'
require 'tmpdir'

module RPEFT
  # LoRA fine-tuning. Keeps the base model weights W0 frozen and learns
  # a low-rank update of rank r, scaled by alpha / r:
  #
  #   W = W0 + delta W
  #   delta W ~= (alpha / r) B A
  #
  # The `rank:` and `alpha:` options are exactly that r and alpha.
  module LoRA
    POSITIVE_INTEGER_OPTIONS = %i(rank epochs batch_size gradient_accumulation_steps max_length).freeze
    POSITIVE_NUMBER_OPTIONS = %i(alpha learning_rate).freeze
    # PEFT's shorthand for every linear layer but the output layer.
    ALL_LINEAR = 'all-linear'
    # Those of train, for a trial of a search, which gives only some; see Search.
    DEFAULTS = {
      rank: 8, alpha: 16, dropout: 0.05, target_modules: ALL_LINEAR, epochs: 3, batch_size: 4, learning_rate: 2e-4, max_length: 512, train_on_prompt: false,
      quantization: nil, checkpoints: false, resume: false, early_stopping_patience: nil, eval_split: nil, gradient_accumulation_steps: 1,
      gradient_checkpointing: nil, seed: 42, provenance: false
    }.freeze
    private_constant :DEFAULTS
    # What NumPy takes, which Transformers seeds along with PyTorch.
    SEEDS = (0...(2**32))
    # Kept for code written against 0.6.0, where the types were defined here.
    QUANTIZATIONS = Quantization::TYPES

    class << self
      # A block, if given, is called with a Progress for every logged training step and every evaluation.
      # provenance: true records the file names and SHA-256 digests of the datasets in the adapter, which go wherever its
      # directory does.
      def train(model:, dataset:, eval_dataset: nil, rank: 8, alpha: 16, dropout: 0.05, target_modules: ALL_LINEAR, epochs: 3, batch_size: 4, learning_rate: 2e-4, max_length: 512, train_on_prompt: false, quantization: nil, output_dir: nil, device: :auto, checkpoints: false, resume: false, early_stopping_patience: nil, eval_split: nil, gradient_accumulation_steps: 1, gradient_checkpointing: nil, seed: 42, provenance: false, &on_progress)
        options = {
          rank: rank,
          alpha: alpha,
          dropout: dropout,
          target_modules: all_linear?(target_modules) ? ALL_LINEAR : target_modules,
          epochs: epochs,
          batch_size: batch_size,
          gradient_accumulation_steps: gradient_accumulation_steps,
          gradient_checkpointing: gradient_checkpointing,
          learning_rate: learning_rate,
          max_length: max_length,
          train_on_prompt: train_on_prompt,
          quantization: quantization,
          checkpoints: checkpoints,
          resume: resume,
          early_stopping_patience: early_stopping_patience,
          eval_split: eval_split,
          seed: seed,
          provenance: provenance
        }
        run(Arguments.model(model, 'model'), dataset, eval_dataset, output_dir, device, options, on_progress)
      end

      # Trains once for every combination of the values in grid: and returns a Search, whose adapter is that of the lowest
      # validation loss, so eval_dataset: or eval_split: is required. grid: is a Hash of options to Arrays of values, such as
      # {rank: [8, 16], learning_rate: [1e-4, 2e-4]}; the other options are those of train, the same in every trial.
      # The best adapter so far is at output_dir:, which must be new or empty, also when the search is interrupted.
      # A trial that fails to train is recorded and the search goes on. A block is called with each Search::Trial.
      def search(model:, dataset:, grid:, eval_dataset: nil, eval_split: nil, output_dir: nil, **options, &on_trial)
        unknown = options.keys - Search::OPTIONS
        raise ArgumentError, "unknown keyword#{'s' if unknown.size > 1}: #{unknown.map(&:inspect).join(', ')}" unless unknown.empty?

        Search.new(
          model: Arguments.model(model, 'model'), dataset: dataset, eval_dataset: eval_dataset, output_dir: output_dir && Arguments.path(output_dir, 'output_dir'),
          grid: grid, options: options.merge(eval_split: eval_split), on_trial: on_trial
        ).run
      end

      # @api private
      def validate_search(grid, options, eval_dataset)
        unless grid.is_a?(Hash) && !grid.empty? && grid.values.all? { |values| values.is_a?(Array) && !values.empty? && values.uniq.size == values.size }
          raise ConfigurationError, "grid must be a Hash of options to Arrays of different values, such as {rank: [8, 16]}, got #{grid.inspect}"
        end

        refused = grid.keys - Search::GRID_OPTIONS
        unless refused.empty?
          raise ConfigurationError, "grid takes #{Search::GRID_OPTIONS.join(', ')}, by which validation losses can be compared, not #{refused.map(&:inspect).join(', ')}"
        end

        twice = grid.keys & options.keys
        raise ConfigurationError, "#{twice.first} is given both in grid: and on its own" unless twice.empty?
        raise ConfigurationError, 'a search compares validation losses, so it requires an eval_dataset: or eval_split:' unless eval_dataset || options[:eval_split]

        validate_eval_split(options[:eval_split], eval_dataset)
        validate_early_stopping(options[:early_stopping_patience], true, false)
        Device.validate(options.fetch(:device, :auto))
      end

      # @api private
      def validate_trial(options)
        validate_options(trial_options(options))
      end

      # @api private
      #
      # Trains as train does, but for failures: they hold nothing of Python's, which would keep the model in memory.
      def run_trial(model, dataset, eval_dataset, output_dir, options)
        run(model, dataset, eval_dataset, output_dir, options.fetch(:device, :auto), trial_options(options), nil, detached: true)
      end

      # @api private
      #
      # Goes on training source, an Adapter, whose own files settle the options about the adapter itself; see Adapter#train.
      def continue(source, dataset:, eval_dataset:, output_dir:, device:, on_progress:, **options)
        options[:quantization] = source.trained_quantization
        run(Arguments.model(source.base_model, 'base_model'), dataset, eval_dataset, output_dir, device, options, on_progress, source)
      end

      # Reads the dataset as train would with these options, with the base model's tokenizer alone, and returns
      # a DatasetCheck: the records that would stop training, those it would skip, those that repeat or contradict others,
      # and the lengths of the examples. eval_dataset: is only compared with, for examples that are in both.
      # Nothing is trained and the model's weights are not loaded.
      def check_dataset(model:, dataset:, eval_dataset: nil, max_length: 512, train_on_prompt: false)
        model = Arguments.model(model, 'model')
        if !max_length.is_a?(Integer) || !max_length.positive?
          raise ConfigurationError, "max_length must be a positive Integer, got #{max_length.inspect}"
        end

        validate_train_on_prompt(train_on_prompt)

        DatasetCheck.run(model: model, dataset: dataset, eval_dataset: eval_dataset, max_length: max_length, train_on_prompt: train_on_prompt)
      end

      private

      def trial_options(options)
        merged = DEFAULTS.merge(options.except(:device))
        merged[:target_modules] = ALL_LINEAR if all_linear?(merged[:target_modules])
        merged
      end

      def run(model, dataset, eval_dataset, output_dir, device, options, on_progress, source = nil, detached: false)
        output_dir = Arguments.path(output_dir, 'output_dir') if output_dir
        validate_options(options)
        validate_resume(options[:resume], output_dir)
        validate_eval_split(options[:eval_split], eval_dataset)
        validate_early_stopping(options[:early_stopping_patience], eval_dataset || options[:eval_split], options[:resume])
        Directory.refuse_overlap(source.path, output_dir) if source && output_dir
        training_dataset = Dataset.coerce(dataset)
        source&.refuse_format(training_dataset.format)
        evaluation_dataset = coerce_eval_dataset(eval_dataset, training_dataset)
        adapter_dir = prepare_output_dir(output_dir)
        resolved_device = Device.resolve(device)

        options[:eval_dataset] = evaluation_dataset
        options[:dataset_format] = training_dataset.format.to_s
        provenance = {'earlier_runs' => source ? Provenance.earlier_runs(source, data: options[:provenance]) : []}
        if options[:provenance]
          provenance.update(
            'dataset' => training_dataset.name, 'dataset_sha256' => training_dataset.sha256,
            'eval_dataset' => evaluation_dataset&.name, 'eval_dataset_sha256' => evaluation_dataset&.sha256
          )
        end
        payload = request_payload(model, training_dataset, adapter_dir, resolved_device, options, source).merge('provenance' => provenance)
        result = run_backend(payload, on_progress, detached)
        if options[:provenance]
          changed = {'dataset_sha256' => training_dataset, 'eval_dataset_sha256' => evaluation_dataset}.compact.reject { |name, given| given.sha256?(provenance[name]) }.keys
          result = result.merge('unknown_provenance' => [*result['unknown_provenance'], *changed])
        end

        adapter = build_adapter(
          adapter_dir: adapter_dir,
          model: model,
          provenance: provenance,
          device: resolved_device,
          options: options,
          result: result,
          continued: !source.nil?
        )
      ensure
        # A temporary directory is never returned to the caller, so a failed or interrupted run leaves nothing anyone
        # could resume from. An explicit output_dir is kept for resume: true.
        FileUtils.rm_rf(adapter_dir) if adapter_dir && output_dir.nil? && !adapter
        # Datasets given as Dataset objects belong to the caller and may be reused for another run.
        training_dataset.discard if training_dataset && !training_dataset.equal?(dataset)
        evaluation_dataset.discard if evaluation_dataset && !evaluation_dataset.equal?(eval_dataset)
      end

      # The backend is given a block even when the caller gave none: an exception raised while the block runs ends the run,
      # and Interrupt is such an exception, so Ctrl-C then ends a run at the next logged step rather than after the last one.
      def run_backend(payload, on_progress, detached)
        RPEFT.backend.train_lora(payload, **(detached ? {detached: true} : {})) do |entry|
          on_progress&.call(Progress.new(entry))
        end
      end

      def validate_options(options)
        # An adapter trained further has settled those about the adapter.
        POSITIVE_INTEGER_OPTIONS.each do |key|
          next unless options.key?(key)

          value = options[key]
          if !value.is_a?(Integer) || !value.positive?
            raise ConfigurationError, "#{key} must be a positive Integer, got #{value.inspect}"
          end
        end
        POSITIVE_NUMBER_OPTIONS.each do |key|
          next unless options.key?(key)

          value = options[key]
          # Others, such as a Rational, reach Python as text, and an infinite one not at all.
          unless [Integer, Float].any? { |type| value.is_a?(type) } && value.positive? && value.finite?
            raise ConfigurationError, "#{key} must be a positive number, a finite Integer or Float, got #{value.inspect}"
          end
        end
        validate_dropout(options[:dropout]) if options.key?(:dropout)
        validate_target_modules(options[:target_modules])
        validate_train_on_prompt(options[:train_on_prompt])
        validate_gradient_checkpointing(options[:gradient_checkpointing])
        unless [true, false].include?(options[:provenance])
          raise ConfigurationError, "provenance must be true or false, got #{options[:provenance].inspect}"
        end

        Quantization.validate(options[:quantization])
        return if options[:seed].is_a?(Integer) && SEEDS.cover?(options[:seed])

        raise ConfigurationError, "seed must be an Integer from 0 to 2**32 - 1, got #{options[:seed].inspect}"
      end

      def validate_train_on_prompt(train_on_prompt)
        return if [true, false].include?(train_on_prompt)

        raise ConfigurationError, "train_on_prompt must be true or false, got #{train_on_prompt.inspect}"
      end

      def validate_gradient_checkpointing(value)
        return if [nil, true, false].include?(value)

        raise ConfigurationError, "gradient_checkpointing must be nil, true, or false, got #{value.inspect}"
      end

      def validate_dropout(dropout)
        return if [Integer, Float].any? { |type| dropout.is_a?(type) } && dropout >= 0 && dropout < 1

        raise ConfigurationError, "dropout must be an Integer or Float within 0.0...1.0, got #{dropout.inspect}"
      end

      def validate_target_modules(target_modules)
        return if target_modules.nil? || target_modules == ALL_LINEAR

        if !target_modules.is_a?(Array) || target_modules.empty? || !target_modules.all?(String)
          raise ConfigurationError, "target_modules must be 'all-linear', nil (PEFT's defaults for the model), or a non-empty Array of Strings, got #{target_modules.inspect}"
        end
        return if target_modules.none? { |name| all_linear?(name) }

        # PEFT would look for a layer of that name, and train without it as long as another name matches.
        raise ConfigurationError, "target_modules takes 'all-linear' alone, as a String, not in an Array, got #{target_modules.inspect}"
      end

      # In any case, as PEFT takes it.
      def all_linear?(target_modules)
        target_modules.is_a?(String) && target_modules.casecmp(ALL_LINEAR)&.zero?
      end

      # Without an explicit output_dir every run gets a fresh temporary directory, so there would never be a checkpoint of an earlier run to resume from.
      def validate_resume(resume, output_dir)
        return if !resume || !output_dir.nil?

        raise ConfigurationError, 'resume: true requires an explicit output_dir: to find the previous checkpoints'
      end

      def validate_eval_split(eval_split, eval_dataset)
        Dataset.validate_split(eval_split)
        return if eval_split.nil? || !eval_dataset

        raise ConfigurationError, 'eval_split: holds out a part of dataset:, so it cannot be combined with an eval_dataset:'
      end

      def validate_early_stopping(patience, evaluated, resume)
        return if patience.nil?

        if !patience.is_a?(Integer) || !patience.positive?
          raise ConfigurationError, "early_stopping_patience must be a positive Integer, got #{patience.inspect}"
        end
        raise ConfigurationError, 'early_stopping_patience requires an eval_dataset: or eval_split:, whose loss tells when to stop' unless evaluated
        return unless resume

        # The best adapter so far is kept in memory, so it is gone with the run that is resumed.
        raise ConfigurationError, 'early_stopping_patience cannot be combined with resume: true'
      end

      def coerce_eval_dataset(eval_dataset, training_dataset)
        return nil unless eval_dataset

        dataset = Dataset.coerce(eval_dataset)
        return dataset if Dataset.comparable?(dataset.format, training_dataset.format)

        # Raised before train assigns the dataset, so its ensure clause cannot discard it.
        dataset.discard unless dataset.equal?(eval_dataset)
        raise ConfigurationError, "eval_dataset format (#{dataset.format}) must match dataset format (#{training_dataset.format})"
      end

      def prepare_output_dir(output_dir)
        return Dir.mktmpdir('rpeft-adapter-') unless output_dir

        # TRAINER_DIR marks a run that stopped before saving the adapter, which resume: true picks up.
        Directory.prepare(output_dir, markers: [*Adapter::REPLACE_MARKERS, Adapter::TRAINER_DIR])
      end

      def request_payload(model, dataset, adapter_dir, device, options, source)
        payload = {
          'base_model' => model,
          'adapter_path' => source&.path,
          'dataset_path' => dataset.path,
          'dataset_format' => dataset.backend_format,
          'output_dir' => adapter_dir,
          'text_field' => 'text',
          'device' => device.to_s,
          'max_length' => options[:max_length],
          'epochs' => options[:epochs],
          'batch_size' => options[:batch_size],
          'gradient_accumulation_steps' => options[:gradient_accumulation_steps],
          'gradient_checkpointing' => options[:gradient_checkpointing],
          'learning_rate' => options[:learning_rate],
          'train_on_prompt' => options[:train_on_prompt],
          'quantization' => options[:quantization]&.to_s,
          'logging_steps' => 5,
          'seed' => options[:seed],
          'trust_remote_code' => false,
          'save_strategy' => options[:checkpoints] ? 'epoch' : 'no',
          'resume_from_checkpoint' => options[:resume],
          'early_stopping_patience' => options[:early_stopping_patience],
          'eval_split' => options[:eval_split],
          # Read from the adapter's own config where there is one to go on with.
          'lora' => source ? {} : lora_payload(options)
        }
        if options[:eval_dataset]
          payload['eval_dataset_path'] = options[:eval_dataset].path
          payload['eval_dataset_format'] = options[:eval_dataset].backend_format
        end

        payload
      end

      def lora_payload(options)
        {
          'r' => options[:rank],
          'alpha' => options[:alpha],
          'dropout' => options[:dropout],
          'target_modules' => options[:target_modules]
        }
      end

      def build_adapter(adapter_dir:, model:, provenance:, device:, options:, result:, continued:)
        if continued
          options = options.merge(result.dig('effective_config', 'lora').slice('alpha', 'dropout').transform_keys(&:to_sym))
          options[:rank] = result.dig('effective_config', 'lora', 'r')
        end
        target_modules = result.dig('effective_config', 'lora', 'target_modules') || options[:target_modules]
        metadata = build_metadata(
          model: model,
          provenance: provenance,
          device: device,
          options: options,
          target_modules: target_modules,
          result: result,
          continued: continued
        )
        File.write(File.join(adapter_dir, Adapter::METADATA_FILE), "#{JSON.pretty_generate(metadata)}\n")
        # In place of the template PEFT wrote moments before; the directory is this run's own.
        AdapterCard.write(adapter_dir, metadata)

        Adapter.new(
          path: adapter_dir,
          base_model: model,
          rank: options[:rank],
          alpha: options[:alpha],
          dropout: options[:dropout],
          target_modules: target_modules,
          metadata: metadata
        )
      end

      def build_metadata(model:, provenance:, device:, options:, target_modules:, result:, continued:)
        # What was not the same for a checkpoint the run was resumed from is not claimed for the whole of it.
        unknown = result['unknown_provenance'] || []
        {
          'schema_version' => 1,
          'rpeft_version' => VERSION,
          'kind' => 'lora_adapter',
          'base_model' => model,
          **{'base_model_revision' => result['base_model_revision']}.except(*unknown),
          'created_at' => Time.now.iso8601,
          'lora' => {
            'rank' => options[:rank],
            'alpha' => options[:alpha],
            'dropout' => options[:dropout],
            'target_modules' => target_modules
          },
          'training' => {
            # Whether it went on from an earlier adapter, whose runs are in earlier_runs, or null there if they are unknown.
            'continued' => continued,
            'earlier_runs' => unknown.include?('earlier_runs') ? nil : provenance['earlier_runs'],
            **provenance.slice('dataset', 'dataset_sha256').except(*unknown),
            'examples' => result['num_examples'],
            'dataset_format' => options[:dataset_format],
            'epochs' => options[:epochs],
            'batch_size' => options[:batch_size],
            'gradient_accumulation_steps' => options[:gradient_accumulation_steps],
            'gradient_checkpointing' => result['gradient_checkpointing'],
            'eval_batch_size' => result['eval_batch_size'],
            'learning_rate' => options[:learning_rate],
            'seed' => options[:seed],
            'max_length' => options[:max_length],
            'train_on_prompt' => options[:train_on_prompt],
            'quantization' => result['quantization'],
            'skipped_examples' => result['skipped_examples'],
            'eval_skipped_examples' => result['eval_skipped_examples'],
            **provenance.slice('eval_dataset', 'eval_dataset_sha256').except(*unknown),
            'eval_split' => options[:eval_split],
            'eval_examples' => result['eval_examples'],
            'device' => result['device'] || device.to_s,
            'train_loss' => result['final_loss'],
            'eval_loss' => result['eval_loss'],
            'completed_epochs' => result['completed_epochs'],
            'early_stopping_patience' => options[:early_stopping_patience],
            'best_epoch' => result['best_epoch'],
            'stopped_early' => result['stopped_early'],
            'duration_seconds' => result['train_runtime_seconds'],
            'history' => result['history']
          }
        }
      end
    end
  end
end
