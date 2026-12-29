# frozen_string_literal: true

module RPEFT
  module CLI
    # @api private
    class LoRASearch < Command
      include TrainingOptions

      # Not the target modules, whose commas already separate the modules of a single choice.
      TUNABLE_OPTIONS = %i(rank alpha dropout learning_rate epochs).freeze
      PASSTHROUGH_OPTIONS = %i(
        target_modules batch_size gradient_accumulation_steps gradient_checkpointing seed max_length train_on_prompt quantization device
        eval_dataset eval_split early_stopping_patience provenance
      ).freeze

      private

      def option_parser(options)
        OptionParser.new do |o|
          o.banner = <<~BANNER
            Usage: rpeft lora search --model MODEL --dataset FILE {--eval-split F | --eval-dataset FILE} --output DIR [options]

            Trains once for every combination of the values given and keeps the adapter with the lowest validation loss.
            Give at least one of #{format_options(TUNABLE_OPTIONS)} several values, separated by commas.

          BANNER
          o.on('--model MODEL', 'Base model (Hugging Face id or local path)') do |v|
            options[:model] = v
          end
          data_options(o, options)
          o.on('--output DIR', 'New or empty directory, which gets the best adapter') do |v|
            options[:output] = v
          end
          run_options(o, options)
        end
      end

      def tunable_option(parser, options, key, placeholder, type, description)
        parser.on("#{format_options([key])} #{placeholder}[,#{placeholder}...]", description) do |v|
          options[key] = numbers(v, type)
        end
      end

      # OptionParser's own Array leaves out an empty value at the end.
      def numbers(list, type)
        elements = list.split(',', -1)
        raise invalid(list, 'empty value') if elements.empty? || elements.any?(&:empty?)

        numbers = elements.map { |element| number(element, type) }
        raise invalid(list, 'repeated value') unless numbers.uniq.size == numbers.size

        numbers
      end

      # As OptionParser takes the number for `rpeft lora train`, where 010 is 8, for one.
      def number(element, type)
        number = nil
        parser = OptionParser.new
        parser.on('--number N', type) do |v|
          number = v
        end
        parser.parse(["--number=#{element}"])

        number
      rescue OptionParser::ParseError
        raise OptionParser::InvalidArgument, element
      end

      def invalid(list, reason)
        OptionParser::InvalidArgument.new(list).tap { |error| error.reason = reason }
      end

      def required_options
        %i(model dataset output)
      end

      def usage_violation(options)
        return '--eval-split cannot be combined with --eval-dataset' if options.key?(:eval_split) && options.key?(:eval_dataset)
        return '--eval-split or --eval-dataset is required, as the runs are compared by their validation loss' unless options.key?(:eval_split) || options.key?(:eval_dataset)
        return if TUNABLE_OPTIONS.any? { |key| options.key?(key) && options[key].size > 1 }

        "give at least one of #{format_options(TUNABLE_OPTIONS)} several values, separated by commas, or use rpeft lora train for a single run"
      end

      def execute(options)
        # In the order they were given, which is that of the runs.
        tunable = options.slice(*(options.keys & TUNABLE_OPTIONS))
        grid, settled = tunable.partition { |_key, values| values.size > 1 }.map(&:to_h)
        shared = settled.transform_values(&:first).merge(options.slice(*PASSTHROUGH_OPTIONS))
        total = grid.values.map(&:size).inject(:*)

        search = report_what_is_there(File.expand_path(options[:output]), total) { |on_trial|
          LoRA.search(model: options[:model], dataset: options[:dataset], output_dir: options[:output], grid: grid, **shared, &on_trial)
        }
        return 1 unless search

        @out.puts "Best: #{given(search.best.options)}"
        @out.puts "Adapter saved to #{printable(search.adapter.path)}"
        0
      end

      # Yields what is called with each trial. The search is over early for an Interrupt or an error, which the best adapter
      # so far outlives; and with an error too when every run failed, each of which has been told of by then.
      def report_what_is_there(output, total)
        trials = []

        yield(lambda do |trial|
          trials << trial
          @out.puts "Run #{trials.size} of #{total}, #{given(trial.options)}: #{outcome(trial)}"
          @out.flush
        end)
      rescue StandardError, Interrupt => e
        if e.is_a?(TrainingError) && trials.size == total && trials.all?(&:failed?)
          @err.puts 'rpeft: no run gave an adapter'
          return
        end

        # It is not there when it could neither be replaced nor be put back, and the error says where it is instead.
        if trials.any? { |trial| !trial.failed? } && File.directory?(output)
          @err.puts "The best adapter so far is at #{printable(output)}"
        end

        raise
      end

      def outcome(trial)
        return "failed: #{one_line(trial.error.message)}" if trial.failed?

        "#{format('validation loss %.4f', trial.eval_loss)}#{best_epoch(trial.metadata['training'])}"
      end

      # The options as they are given on the command line.
      def given(options)
        options.map { |key, value| "#{format_options([key])} #{value}" }.join(' ')
      end
    end
  end
end
