# frozen_string_literal: true

module RPEFT
  module CLI
    # @api private
    class LoRATrain < Command
      include TrainingOptions

      PASSTHROUGH_OPTIONS = %i(
        rank alpha dropout target_modules epochs batch_size gradient_accumulation_steps gradient_checkpointing learning_rate seed max_length train_on_prompt quantization device
        eval_dataset eval_split early_stopping_patience provenance
      ).freeze
      REQUIRED_OPTIONS = %i(model dataset output).freeze
      DRY_RUN_REQUIRED_OPTIONS = %i(model dataset).freeze
      # What an adapter trained further has settled.
      ADAPTER_OPTIONS = %i(rank alpha dropout target_modules quantization).freeze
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
          data_options(o, options)
          o.on('--output DIR', 'Directory to save the trained adapter') do |v|
            options[:output] = v
          end
          run_options(o, options)
          o.on('--dry-run', 'Check the dataset as training would read it, also for repeated and conflicting examples, and train nothing') do
            options[:dry_run] = true
          end
        end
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
    end
  end
end
