# frozen_string_literal: true

module RPEFT
  module CLI
    # @api private
    class LoRATrain < Command
      PASSTHROUGH_OPTIONS = %i(
        rank alpha dropout target_modules epochs batch_size gradient_accumulation_steps gradient_checkpointing learning_rate seed max_length train_on_prompt quantization device
        eval_dataset eval_split early_stopping_patience
      ).freeze
      REQUIRED_OPTIONS = %i(model dataset output).freeze
      DRY_RUN_REQUIRED_OPTIONS = %i(model dataset).freeze
      # What an adapter trained further has settled.
      ADAPTER_OPTIONS = %i(rank alpha dropout target_modules quantization).freeze
      DEVICES = %w(auto cuda mps cpu).freeze
      WARNING_NAMES = {'leak' => 'leaked', 'conflict' => 'conflicting', 'duplicate' => 'repeated'}.freeze

      private

      def option_parser(options)
        OptionParser.new do |o|
          o.banner = 'Usage: rpeft lora train {--model MODEL | --adapter ADAPTER} --dataset FILE {--output DIR | --dry-run} [options]'
          o.on('--model MODEL', 'Base model (Hugging Face id or local path)') do |v|
            options[:model] = v
          end
          o.on('--adapter ADAPTER', 'Adapter to train further (directory or Hugging Face id), kept as it is; --model then overrides its base model') do |v|
            options[:adapter] = v
          end
          o.on('--dataset FILE', %(Training dataset (JSONL with "text", "instruction"/"output", or "messages" lines))) do |v|
            options[:dataset] = v
          end
          o.on('--eval-dataset FILE', 'Validation dataset held out of training, evaluated after every epoch') do |v|
            options[:eval_dataset] = v
          end
          o.on('--eval-split F', Float, 'Hold this share of the dataset out for evaluation instead, such as 0.1') do |v|
            options[:eval_split] = v
          end
          o.on('--early-stopping-patience N', Integer, 'Stop after N epochs without a lower validation loss, and keep the best epoch') do |v|
            options[:early_stopping_patience] = v
          end
          o.on('--output DIR', 'Directory to save the trained adapter') do |v|
            options[:output] = v
          end
          o.on('--rank N', Integer, 'LoRA rank r (default: 8)') do |v|
            options[:rank] = v
          end
          o.on('--alpha N', Float, 'LoRA scaling factor alpha (default: 16)') do |v|
            options[:alpha] = v
          end
          o.on('--dropout F', Float, 'LoRA dropout (default: 0.05)') do |v|
            options[:dropout] = v
          end
          o.on('--target-modules LIST', Array, 'Comma-separated module names, or all-linear for every linear layer (default: auto-detect)') do |v|
            options[:target_modules] = v.size == 1 ? all_linear(v.first) || v : v
          end
          o.on('--epochs N', Integer, 'Training epochs (default: 3)') do |v|
            options[:epochs] = v
          end
          o.on('--batch-size N', Integer, 'Batch size (default: 4)') do |v|
            options[:batch_size] = v
          end
          o.on('--gradient-accumulation-steps N', Integer, 'Batches to accumulate before each update, to save memory (default: 1)') do |v|
            options[:gradient_accumulation_steps] = v
          end
          o.on('--[no-]gradient-checkpointing', 'Recompute activations to save memory (default: as the model is loaded, on for 4-bit)') do |v|
            options[:gradient_checkpointing] = v
          end
          o.on('--learning-rate F', Float, 'Learning rate (default: 0.0002)') do |v|
            options[:learning_rate] = v
          end
          o.on('--seed N', Integer, 'Random seed of the run; the same one repeats it (default: 42)') do |v|
            options[:seed] = v
          end
          o.on('--max-length N', Integer, 'Max token length (default: 512)') do |v|
            options[:max_length] = v
          end
          o.on('--train-on-prompt', 'Also train on the prompt of instruction and chat examples') do
            options[:train_on_prompt] = true
          end
          o.on('--quantization TYPE', Quantization::TYPES.map(&:to_s), 'Load the base model quantized, in nf4 (4-bit, needs bitsandbytes)') do |v|
            options[:quantization] = v.to_sym
          end
          o.on('--device DEVICE', DEVICES,
               'auto, cuda, mps, or cpu (default: auto)') do |v|
            options[:device] = v.to_sym
          end
          o.on('--dry-run', 'Check the dataset as training would read it, also for repeated and conflicting examples, and train nothing') do
            options[:dry_run] = true
          end
        end
      end

      def all_linear(name)
        name if name.casecmp(LoRA::ALL_LINEAR)&.zero?
      end

      def required_options_for(options)
        required = options[:dry_run] ? DRY_RUN_REQUIRED_OPTIONS : REQUIRED_OPTIONS
        options[:adapter] ? required - [:model] : required
      end

      def usage_violation(options)
        settled = options[:adapter] ? ADAPTER_OPTIONS.find { |key| options.key?(key) } : nil
        return "--#{settled.to_s.tr('_', '-')} cannot be combined with --adapter, which goes on as it was trained" if settled
        return '--eval-split cannot be combined with --eval-dataset' if options.key?(:eval_split) && options.key?(:eval_dataset)
        return if !options.key?(:early_stopping_patience) || options.key?(:eval_dataset) || options.key?(:eval_split)

        '--early-stopping-patience requires --eval-dataset or --eval-split'
      end

      def execute(options)
        source = LoRA::Adapter.load(options[:adapter], base_model: options[:model]) if options[:adapter]
        return dry_run(options, source) if options[:dry_run]

        train_options = {dataset: options[:dataset], output_dir: options[:output]}
        train_options[:model] = options[:model] unless source
        PASSTHROUGH_OPTIONS.each do |key|
          train_options[key] = options[key] if options.key?(key)
        end

        adapter = source ? source.train(**train_options) : LoRA.train(**train_options)

        @out.puts "Adapter saved to #{printable(adapter.path)}"
        training = adapter.metadata['training']
        @out.puts format('Training loss (average): %.4f', training['train_loss']) if training['train_loss']
        @out.puts "#{format('Validation loss: %.4f', training['eval_loss'])}#{best_epoch(training)}" if training['eval_loss']
        0
      end

      def best_epoch(training)
        best = training['best_epoch']
        return unless best
        return " (epoch #{best} of #{training['epochs']}, the lowest)" unless training['stopped_early']

        " (epoch #{best}, the lowest; stopped early after epoch #{training['completed_epochs']} of #{training['epochs']})"
      end

      def dry_run(options, source)
        if source
          raise ConfigurationError, 'the base model of the adapter is unknown; give it as --model' unless source.base_model

          options = options.merge(model: source.base_model)
        end
        Dataset.validate_split(options[:eval_split])
        unless options.key?(:eval_dataset)
          report = show(check(options[:dataset], options), options)
          return report&.ok? && goes_on?(source, report) && splits?(report, options[:eval_split]) ? 0 : 1
        end

        # Checked first, as one that cannot be read or has no format is nothing to compare with, which must not cost the
        # training dataset its report.
        evaluation = check(options[:eval_dataset], options)
        training = check(options[:dataset], options, eval_dataset: evaluation.is_a?(DatasetCheck) && evaluation.format ? options[:eval_dataset] : nil)
        reports = {dataset: training, eval_dataset: evaluation}.map { |key, result|
          @out.puts "Dataset:   #{one_line(options[key])}"
          show(result, options).tap { @out.puts }
        }
        formats = reports.filter_map { |report| report&.format }
        comparable = formats.size < 2 || Dataset.comparable?(*formats)
        @out.puts "Formats:   #{comparable ? 'can' : 'cannot'} be used together" if formats.size == 2
        comparable && reports.all? { |report| report&.ok? } && goes_on?(source, reports.first) ? 0 : 1
      end

      def goes_on?(source, report)
        source&.refuse_format(report.format)
        true
      rescue ConfigurationError => e
        @out.puts "Adapter:   #{one_line(e.message)}"
        false
      end

      def splits?(report, share)
        return true unless share

        trained, held = Dataset.split_sizes(report.kept, share)
        @out.puts "Split:     #{held} held out, which leaves #{trained.zero? ? 'none' : count(trained, 'example')} to train on"
        trained.positive?
      end

      # The report on one dataset, or the DatasetError of a file that cannot be read at all.
      def check(path, options, eval_dataset: nil)
        LoRA.check_dataset(
          model: options[:model], dataset: path, eval_dataset: eval_dataset, max_length: options.fetch(:max_length, 512),
          train_on_prompt: options.fetch(:train_on_prompt, false)
        )
      rescue DatasetError => e
        e
      end

      # Prints what check gave, and returns the report if it is one.
      def show(report, options)
        if report.is_a?(DatasetError)
          # The message may hold the file's name, and another file may still have to be shown.
          @err.puts "rpeft: #{one_line(report.message)}"
          return
        end

        @out.puts "Format:    #{report.format ? "#{report.format}, #{count(report.examples, 'example')}" : 'unknown'}"
        tokens = report.tokens
        @out.puts "Tokens:    min #{tokens[:min]}, median #{tokens[:median]}, max #{tokens[:max]} (max_length #{options.fetch(:max_length, 512)})" if tokens
        @out.puts "Skipped:   #{findings(report.skipped, report.skipped_count, 'example', 'with no answer left within max_length')}"
        show_warnings(report)
        @out.puts "Errors:    #{findings(report.errors, report.error_count, 'error', 'that would stop training')}"
        list(report.errors)
        report
      end

      def show_warnings(report)
        return @out.puts('Warnings:  none') if report.warning_count.zero?

        counts = report.warning_counts.reject { |_kind, count| count.zero? }
        summary = counts.map { |kind, count| "#{count} #{WARNING_NAMES.fetch(kind)}" }.join(', ')
        @out.puts "Warnings:  #{summary}, which training would not stop at"
        counts.each do |kind, count|
          listed = report.warnings.select { |warning| warning.kind == kind }
          list(listed)
          @out.puts "  and #{count - listed.size} more #{WARNING_NAMES.fetch(kind)}" if count > listed.size
        end
      end

      def list(found)
        found.each { |finding| @out.puts "  #{[finding.location, one_line(finding.message)].compact.join(': ')}" }
      end

      def findings(listed, total, noun, reason)
        return 'none' if total.zero?

        places = listed.filter_map(&:location)
        summary = "#{count(total, noun)} #{reason}"
        summary += ": #{places.join(', ')}" unless places.empty?
        summary += ", and #{total - places.size} more" if total > places.size && !places.empty?
        summary
      end

      def count(number, noun)
        "#{number} #{noun}#{'s' unless number == 1}"
      end

      # One finding per line, whatever its message holds, so that none can pass for another line of the report.
      def one_line(text)
        printable(text.to_s.gsub("\n", '\\n'))
      end
    end
  end
end
