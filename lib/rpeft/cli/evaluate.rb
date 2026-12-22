# frozen_string_literal: true

require 'json'

module RPEFT
  module CLI
    # @api private
    class Evaluate < Command
      REQUIRED_OPTIONS = %i(adapter dataset).freeze
      PASSTHROUGH_OPTIONS = %i(max_new_tokens limit device).freeze
      DEVICES = %w(auto cuda mps cpu).freeze

      private

      def option_parser(options)
        OptionParser.new do |o|
          o.banner = 'Usage: rpeft evaluate --adapter DIR --dataset FILE [options]'
          o.on('--adapter ADAPTER', 'LoRA adapter (directory or Hugging Face id), evaluated against its base model') do |v|
            options[:adapter] = v
          end
          o.on('--dataset FILE', 'JSONL file of examples in the format the adapter was trained on, instruction or messages') do |v|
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
          o.on('--output FILE', 'Write every example and both answers to this new file as JSONL') do |v|
            options[:output] = v
          end
        end
      end

      def required_options
        REQUIRED_OPTIONS
      end

      def execute(options)
        output = options[:output] && output_path(options[:output])
        evaluate_options = PASSTHROUGH_OPTIONS.select { |key| options.key?(key) }.to_h { |key| [key, options[key]] }
        adapter = LoRA::Adapter.load(options[:adapter], base_model: options[:model])

        evaluation = adapter.evaluate(options[:dataset], **evaluate_options) { |example|
          if output
            @file ||= create(output)
            @file.puts JSON.generate(example.to_h)
            @file.flush
          end
          @err.puts "Evaluated #{example.number}/#{example.total}"
        }

        report(evaluation, options)
        @out.puts "Answers saved to #{printable(output)}" if output
        0
      ensure
        @file&.close
      end

      # Checked now so that a path the file cannot be created at fails before the model loads; the file is created
      # only once there is an answer to write, so a failure before that leaves none behind.
      def output_path(value)
        path = begin
          File.expand_path(value)
        rescue ArgumentError
          raise ConfigurationError, "output #{value.inspect} cannot be expanded to a path"
        end
        raise ConfigurationError, "output directory #{File.dirname(path)} does not exist" unless File.directory?(File.dirname(path))
        raise ConfigurationError, "output #{path} already exists; remove it or choose another path" if taken?(path)

        path
      end

      # A link counts, even one to nothing, as creating the file would go where it leads.
      def taken?(path)
        File.lstat(path)
        true
      rescue Errno::ENOENT
        false
      rescue SystemCallError => e
        raise ConfigurationError, "could not check output #{path}: #{e.message}"
      end

      # Exclusively and readable by the owner alone: the answers repeat the dataset, which may be private, and
      # nothing already at the path, a link included, is followed or overwritten.
      def create(path)
        File.open(path, File::WRONLY | File::CREAT | File::EXCL, 0o600)
      rescue Errno::EEXIST
        raise ConfigurationError, "output #{path} already exists; remove it or choose another path"
      rescue SystemCallError => e
        raise ConfigurationError, "could not create output #{path}: #{e.message}"
      end

      def report(evaluation, options)
        limit_name = options.key?(:max_new_tokens) ? "--max-new-tokens #{options[:max_new_tokens]}" : '--max-new-tokens'
        {'Base model' => :baseline, 'Adapter' => :fine_tuned}.each do |label, side|
          answers = evaluation.examples.map(&side)
          passed = answers.count(&:passed?)
          cut_off = answers.count(&:cut_off?)
          line = "#{"#{label}:".ljust(11)} #{passed}/#{evaluation.size} (#{(passed * 100.0 / evaluation.size).round}%)"
          line += ", #{cut_off} cut off by #{limit_name}" if cut_off.positive?
          @out.puts line
        end
        @out.puts "Both loaded in 4-bit (#{evaluation.quantization}), as the adapter was trained" if evaluation.quantization
      end
    end
  end
end
