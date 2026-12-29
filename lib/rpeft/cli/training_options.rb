# frozen_string_literal: true

module RPEFT
  module CLI
    # @api private
    #
    # What `rpeft lora train` and `rpeft lora search` share: the data, and how a run trains.
    module TrainingOptions
      DEVICES = %w(auto cuda mps cpu).freeze
      # nil in Ruby.
      PEFT_DEFAULTS = 'peft-defaults'

      private

      def data_options(parser, options)
        parser.on('--dataset FILE', %(Training dataset (JSONL with "text", "instruction"/"output", or "messages" lines))) do |v|
          options[:dataset] = v
        end
        parser.on('--eval-dataset FILE', 'Validation dataset held out of training, evaluated after every epoch') do |v|
          options[:eval_dataset] = v
        end
        parser.on('--eval-split F', Float, 'Hold this share of the dataset out for evaluation instead, such as 0.1') do |v|
          options[:eval_split] = v
        end
        parser.on('--early-stopping-patience N', Integer, 'Stop after N epochs without a lower validation loss, and keep the best epoch') do |v|
          options[:early_stopping_patience] = v
        end
      end

      def run_options(parser, options)
        tunable_option(parser, options, :rank, 'N', Integer, 'LoRA rank r (default: 8)')
        tunable_option(parser, options, :alpha, 'N', Float, 'LoRA scaling factor alpha (default: 16)')
        tunable_option(parser, options, :dropout, 'F', Float, 'LoRA dropout (default: 0.05)')
        parser.on('--target-modules LIST', Array, 'all-linear for every linear layer (default), peft-defaults for the few PEFT names, or comma-separated module names') do |v|
          options[:target_modules] = target_modules(v)
        end
        tunable_option(parser, options, :epochs, 'N', Integer, 'Training epochs (default: 3)')
        parser.on('--batch-size N', Integer, 'Batch size (default: 4)') do |v|
          options[:batch_size] = v
        end
        parser.on('--gradient-accumulation-steps N', Integer, 'Batches to accumulate before each update, to save memory (default: 1)') do |v|
          options[:gradient_accumulation_steps] = v
        end
        parser.on('--[no-]gradient-checkpointing', 'Recompute activations to save memory (default: as the model is loaded, on for 4-bit)') do |v|
          options[:gradient_checkpointing] = v
        end
        tunable_option(parser, options, :learning_rate, 'F', Float, 'Learning rate (default: 0.0002)')
        parser.on('--seed N', Integer, 'Random seed of the run; the same one repeats it (default: 42)') do |v|
          options[:seed] = v
        end
        parser.on('--max-length N', Integer, 'Max token length (default: 512)') do |v|
          options[:max_length] = v
        end
        parser.on('--train-on-prompt', 'Also train on the prompt of instruction and chat examples') do
          options[:train_on_prompt] = true
        end
        parser.on('--quantization TYPE', Quantization::TYPES.map(&:to_s), 'Load the base model quantized, in nf4 (4-bit, needs bitsandbytes)') do |v|
          options[:quantization] = v.to_sym
        end
        parser.on('--provenance', 'Record the file names and SHA-256 digests of the datasets in the adapter') do
          options[:provenance] = true
        end
        parser.on('--device DEVICE', DEVICES, 'auto, cuda, mps, or cpu (default: auto)') do |v|
          options[:device] = v.to_sym
        end
      end

      # One that a search can try several values of, which `rpeft lora search` overrides this for.
      def tunable_option(parser, options, key, placeholder, type, description)
        parser.on("#{format_options([key])} #{placeholder}", type, description) do |v|
          options[key] = v
        end
      end

      def target_modules(names)
        return names if names.none? { |name| name.casecmp(PEFT_DEFAULTS)&.zero? } && !(names.size == 1 && names.first.casecmp(LoRA::ALL_LINEAR)&.zero?)
        raise OptionParser::InvalidArgument, "#{names.join(',')} (#{PEFT_DEFAULTS} goes alone)" if names.size > 1

        names.first.casecmp(LoRA::ALL_LINEAR)&.zero? ? LoRA::ALL_LINEAR : nil
      end

      def best_epoch(training)
        best = training['best_epoch']
        return unless best
        return " (epoch #{best} of #{training['epochs']}, the lowest)" unless training['stopped_early']

        " (epoch #{best}, the lowest; stopped early after epoch #{training['completed_epochs']} of #{training['epochs']})"
      end
    end
  end
end
