# frozen_string_literal: true

module RPEFT
  module CLI
    # @api private
    class LoRATrain < Command
      PASSTHROUGH_OPTIONS = %i(
        rank alpha dropout target_modules epochs batch_size learning_rate max_length train_on_prompt quantization device
      ).freeze
      REQUIRED_OPTIONS = %i(model dataset output).freeze
      DRY_RUN_REQUIRED_OPTIONS = %i(model dataset).freeze
      DEVICES = %w(auto cuda mps cpu).freeze

      private

      def option_parser(options)
        OptionParser.new do |o|
          o.banner = 'Usage: rpeft lora train --model MODEL --dataset FILE {--output DIR | --dry-run} [options]'
          o.on('--model MODEL', 'Base model (Hugging Face id or local path)') do |v|
            options[:model] = v
          end
          o.on('--dataset FILE', %(Training dataset (JSONL with "text", "instruction"/"output", or "messages" lines))) do |v|
            options[:dataset] = v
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
          o.on('--target-modules LIST', Array,
               'Comma-separated module names (default: auto-detect)') do |v|
            options[:target_modules] = v
          end
          o.on('--epochs N', Integer, 'Training epochs (default: 3)') do |v|
            options[:epochs] = v
          end
          o.on('--batch-size N', Integer, 'Batch size (default: 4)') do |v|
            options[:batch_size] = v
          end
          o.on('--learning-rate F', Float, 'Learning rate (default: 0.0002)') do |v|
            options[:learning_rate] = v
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
          o.on('--dry-run', "Check the dataset as training would read it, with the model's tokenizer alone, and train nothing") do
            options[:dry_run] = true
          end
        end
      end

      def required_options_for(options)
        options[:dry_run] ? DRY_RUN_REQUIRED_OPTIONS : REQUIRED_OPTIONS
      end

      def execute(options)
        return dry_run(options) if options[:dry_run]

        train_options = {model: options[:model], dataset: options[:dataset],
                         output_dir: options[:output]}
        PASSTHROUGH_OPTIONS.each do |key|
          train_options[key] = options[key] if options.key?(key)
        end

        adapter = LoRA.train(**train_options)

        @out.puts "Adapter saved to #{adapter.path}"
        loss = adapter.metadata.dig('training', 'train_loss')
        @out.puts format('Final training loss: %.4f', loss) if loss
        0
      end

      def dry_run(options)
        max_length = options.fetch(:max_length, 512)
        report = LoRA.check_dataset(
          model: options[:model], dataset: options[:dataset], max_length: max_length,
          train_on_prompt: options.fetch(:train_on_prompt, false)
        )

        @out.puts "Format:    #{report.format ? "#{report.format}, #{count(report.examples, 'example')}" : 'unknown'}"
        tokens = report.tokens
        @out.puts "Tokens:    min #{tokens[:min]}, median #{tokens[:median]}, max #{tokens[:max]} (max_length #{max_length})" if tokens
        @out.puts "Skipped:   #{findings(report.skipped, report.skipped_count, 'example', 'with no answer left within max_length')}"
        @out.puts "Errors:    #{findings(report.errors, report.error_count, 'error', 'that would stop training')}"
        report.errors.each do |error|
          @out.puts "  #{[error.location, one_line(error.message)].compact.join(': ')}"
        end
        report.ok? ? 0 : 1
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
