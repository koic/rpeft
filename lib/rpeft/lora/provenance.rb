# frozen_string_literal: true

module RPEFT
  module LoRA
    # @api private
    #
    # What the metadata of an adapter tells of where it comes from: the base model, the settings, the data, and the runs
    # before, if it was trained further. The metadata may be anyone's, and lack what an earlier RPEFT did not record.
    module Provenance
      LORA_KEYS = %w(rank alpha dropout target_modules).freeze
      # What is told of a run, here and in the earlier runs of an adapter trained further.
      RUN_KEYS = %w(
        dataset dataset_sha256 examples dataset_format train_on_prompt max_length epochs completed_epochs best_epoch early_stopping_patience batch_size
        gradient_accumulation_steps learning_rate seed eval_dataset eval_dataset_sha256 eval_split
      ).freeze
      FILE_NAMES = %w(dataset eval_dataset).freeze
      # What tells whose data it is, recorded only when asked.
      DATA_KEYS = %w(dataset dataset_sha256 eval_dataset eval_dataset_sha256).freeze
      # Those compared, by their names in the metadata and in the order they are shown.
      NAMES = ['base_model', 'base_model_revision', *LORA_KEYS, 'quantization', *RUN_KEYS, 'earlier_runs', 'train_loss', 'eval_loss', 'rpeft_version'].freeze
      PEFT_NAMES = {
        'base_model' => 'base_model_name_or_path', 'rank' => 'r', 'alpha' => 'lora_alpha', 'dropout' => 'lora_dropout', 'target_modules' => 'target_modules'
      }.freeze
      MAX_TEXT = 1000
      MAX_RUNS = 100

      module_function

      # What the adapter records, by the names above, whatever it was loaded with. A name that is missing is not recorded.
      def values(adapter)
        metadata = hash(adapter.metadata)
        return peft_values(adapter) if metadata.empty?

        training = hash(metadata['training'])
        found = [metadata, hash(metadata['lora']), training].zip([%w(base_model base_model_revision rpeft_version), LORA_KEYS, ['quantization', *RUN_KEYS, 'train_loss', 'eval_loss']])
                                                            .map { |given, names| given.slice(*names) }.reduce(:merge)
        runs = recorded_runs(training)
        found['earlier_runs'] = runs if runs

        found.slice(*NAMES).sort_by { |name, _| NAMES.index(name) }.to_h
      end

      # null, which says that there is none, is not the same as nothing recorded, though both are nil here.
      def differences(earlier, later)
        before, after = [earlier, later].map { |adapter| values(adapter) }

        NAMES.reject { |name| before.key?(name) == after.key?(name) && comparable(before[name]) == comparable(after[name]) }.to_h { |name| [name, [before[name], after[name]]] }
      end

      # The runs an adapter that goes on from this one has behind it, oldest first. One that is unknown is an empty Hash.
      # Unless data: is true, their data is left out, as whoever trains further may not know that it is recorded.
      def earlier_runs(adapter, data: false)
        metadata = hash(adapter.metadata)
        training = hash(metadata['training'])
        before = recorded_runs(training) || [{}]

        runs = [*before.map { |run| clean(hash(run)) }, clean(metadata.merge(training))]
        # What is dropped, or was unknown, still shows.
        runs = [{}, *runs.last(MAX_RUNS - 1)] if runs.size > MAX_RUNS
        data ? runs : runs.map { |run| run.except(*DATA_KEYS) }
      end

      def peft_values(adapter)
        file = File.join(adapter.path, Adapter::PEFT_CONFIG_FILE)
        return {} unless File.file?(file)

        config = Adapter.parse_json_object(file)
        PEFT_NAMES.select { |_, name| config.key?(name) }.transform_values { |name| config[name] }
      end
      private_class_method :peft_values

      # nil when unknown: an earlier RPEFT recorded only whether there were any, and a run resumed through another adapter
      # than it was started from records null.
      def recorded_runs(training)
        runs = training['earlier_runs']
        return runs if runs.is_a?(Array)

        [] if !training.key?('earlier_runs') && training['continued'] != true
      end
      private_class_method :recorded_runs

      def clean(run)
        kept = run.slice('created_at', 'rpeft_version', 'base_model', 'base_model_revision', *RUN_KEYS).select { |_, value| plain?(value) }
        kept.to_h { |name, value| [name, value.is_a?(String) ? text(name, value) : value] }
      end
      private_class_method :clean

      def plain?(value)
        value.is_a?(String) || value.is_a?(Integer) || (value.is_a?(Float) && value.finite?) || [true, false, nil].include?(value)
      end
      private_class_method :plain?

      # Without the paths of whoever made the adapter, as this goes into another one, which may be pushed.
      def text(name, value)
        value = value.scrub
        return (value if Arguments.hub_id?(value)) if name == 'base_model'

        value = value.split(%r|[/\\]|).last if FILE_NAMES.include?(name)
        value && value[0, MAX_TEXT]
      end
      private_class_method :text

      def comparable(value)
        value.is_a?(Array) && value.all?(String) ? value.sort : value
      end
      private_class_method :comparable

      def hash(value)
        value.is_a?(Hash) ? value : {}
      end
      private_class_method :hash
    end
  end
end
