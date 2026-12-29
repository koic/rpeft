# frozen_string_literal: true

module RPEFT
  module CLI
    # @api private
    class Evaluate < Command
      # Of the adapter's own model, which Ollama has chosen for one of its models.
      ADAPTER_OPTIONS = %i(model device record provenance).freeze
      PASSTHROUGH_OPTIONS = %i(max_new_tokens limit device record provenance).freeze
      DEVICES = %w(auto cuda mps cpu).freeze
      BROKEN_SHOWN = 20
      # Apart from 1, so that a script can tell an adapter that is worse from an evaluation that did not run.
      WORSE = 3

      private

      def option_parser(options)
        OptionParser.new do |o|
          o.banner = 'Usage: rpeft evaluate {--adapter ADAPTER | --ollama NAME} --dataset FILE [options]'
          o.on('--adapter ADAPTER', 'LoRA adapter (directory or Hugging Face id), evaluated against its base model') do |v|
            options[:adapter] = v
          end
          o.on('--ollama NAME', 'Model registered with Ollama, evaluated as Ollama runs it, on the server OLLAMA_HOST names or this machine') do |v|
            options[:ollama] = v
          end
          o.on('--dataset FILE', 'JSONL file of examples in the format the model was trained on, instruction or messages') do |v|
            options[:dataset] = v
          end
          o.on('--model MODEL', 'Base model directory or Hugging Face model id (default: the one the adapter records)') do |v|
            options[:model] = v
          end
          o.on('--max-new-tokens N', Integer, 'Maximum number of tokens per answer (default: 256)') do |v|
            options[:max_new_tokens] = v
          end
          o.on('--limit N', Integer, 'Evaluate the first N examples alone') do |v|
            options[:limit] = v
          end
          o.on('--device DEVICE', DEVICES, 'auto, cuda, mps, or cpu (default: auto)') do |v|
            options[:device] = v.to_sym
          end
          o.on('--against FILE', 'Compare with an earlier evaluation, a file that --output wrote') do |v|
            options[:against] = v
          end
          o.on('--fail-if-worse', 'Exit with 3 if fewer questions are answered rightly than in --against') do
            options[:fail_if_worse] = true
          end
          o.on('--record', 'Add the scores to the metadata of the adapter, which rpeft lora show shows') do
            options[:record] = true
          end
          o.on('--provenance', 'With --record, add the file name and SHA-256 digest of the dataset too') do
            options[:provenance] = true
          end
          o.on('--output FILE', 'Write every example and its answers to this new file as JSONL') do |v|
            options[:output] = v
          end
        end
      end

      def required_options_for(options)
        options[:ollama] ? %i(dataset) : %i(adapter dataset)
      end

      def usage_violation(options)
        return '--provenance needs --record' if options[:provenance] && !options[:record]
        return '--fail-if-worse needs --against' if options[:fail_if_worse] && !options[:against]
        return unless options[:ollama]
        return '--ollama cannot be combined with --adapter' if options[:adapter]

        refused = ADAPTER_OPTIONS.find { |key| options.key?(key) }
        "--#{refused} cannot be combined with --ollama, which runs the model as it was registered" if refused
      end

      def execute(options)
        if options[:record] && LoRA::HubAdapter.id?(options[:adapter])
          raise ConfigurationError, "--record needs an adapter in a directory of yours, and #{options[:adapter]} is on the Hugging Face Hub"
        end

        # Both checked now so that a wrong path fails before the model loads. The file is created only once there is an
        # answer to write, so a failure before that leaves none behind.
        earlier = options[:against] && Evaluation::Saved.read(options[:against], options[:ollama] ? :answer : :fine_tuned)
        output = options[:output] && Evaluation::Saved.new_path(options[:output])
        evaluate_options = PASSTHROUGH_OPTIONS.select { |key| options.key?(key) }.to_h { |key| [key, options[key]] }
        evaluation = evaluate(options, evaluate_options) { |example|
          if output
            @file ||= Evaluation::Saved.create(output)
            @file.puts Evaluation::Saved.line(example)
            @file.flush
          end
          @err.puts "Evaluated #{example.number}/#{example.total}"
        }

        options[:ollama] ? report_ollama(evaluation, options) : report(evaluation, options)
        comparison = evaluation.compare_answers(earlier) if earlier
        report_comparison(comparison) if comparison
        @out.puts "Scores recorded in #{Evaluation::Saved.one_line(options[:adapter])}" if options[:record]
        @out.puts "Answers saved to #{Evaluation::Saved.one_line(output)}" if output
        return 0 unless options[:fail_if_worse] && comparison.worse?

        @err.puts "rpeft: the score fell from #{comparison.earlier_passed}/#{comparison.size} to #{comparison.passed}/#{comparison.size}"
        WORSE
      ensure
        @file&.close
      end

      def evaluate(options, evaluate_options, &on_example)
        return Ollama.evaluate(options[:ollama], options[:dataset], **evaluate_options, &on_example) if options[:ollama]

        LoRA::Adapter.load(options[:adapter], base_model: options[:model]).evaluate(options[:dataset], **evaluate_options, &on_example)
      end

      def report(evaluation, options)
        {'Base model' => :baseline, 'Adapter' => :fine_tuned}.each do |label, side|
          report_answers(label, evaluation.examples.map(&side), options)
        end
        @out.puts "Both loaded in 4-bit (#{evaluation.quantization}), as the adapter was trained" if evaluation.quantization
      end

      def report_ollama(evaluation, options)
        report_answers('Ollama', evaluation.examples.map(&:answer), options)
        return unless evaluation.sampled?

        @out.puts 'The model samples its answers, so another evaluation may give another score.'
        @out.puts 'Register it again with RPEFT 0.18.1 or later to have the most likely ones.' unless evaluation.temperature
      end

      def report_comparison(comparison)
        line = "Earlier:    #{share(comparison.earlier_passed, comparison.size)}"
        if comparison.added.positive? || comparison.removed.positive?
          line += ", now #{share(comparison.passed, comparison.size)} on the same questions; #{comparison.added} new and #{comparison.removed} gone are left out"
        end
        @out.puts line
        @out.puts "#{comparison.fixed.size} fixed, #{comparison.broken.size} broken"
        return if comparison.broken.empty?

        numbers = comparison.broken.map { |change| change.example.number }
        more = numbers.size - BROKEN_SHOWN
        @out.puts "Broken: #{numbers.first(BROKEN_SHOWN).join(', ')}#{" and #{more} more" if more.positive?}"
      end

      def share(passed, size)
        "#{passed}/#{size} (#{(passed * 100.0 / size).round}%)"
      end

      def report_answers(label, answers, options)
        limit_name = options.key?(:max_new_tokens) ? "--max-new-tokens #{options[:max_new_tokens]}" : '--max-new-tokens'
        passed = answers.count(&:passed?)
        cut_off = answers.count(&:cut_off?)
        line = "#{"#{label}:".ljust(11)} #{share(passed, answers.size)}"
        line += ", #{cut_off} cut off by #{limit_name}" if cut_off.positive?
        @out.puts line
      end
    end
  end
end
