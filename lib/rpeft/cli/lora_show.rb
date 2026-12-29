# frozen_string_literal: true

module RPEFT
  module CLI
    # @api private
    class LoRAShow < Command
      LABELS = {
        'dataset_sha256' => 'Dataset SHA-256', 'eval_dataset_sha256' => 'Eval dataset SHA-256', 'rpeft_version' => 'RPEFT version'
      }.freeze
      # Long enough to tell two apart, as Git abbreviates a commit.
      ABBREVIATED = 12
      # Null where there is nothing to tell, so that only their absence says anything.
      EXPECTED = %w(base_model_revision dataset_sha256 examples eval_dataset_sha256 earlier_runs).freeze

      private

      def option_parser(options)
        OptionParser.new do |o|
          o.banner = 'Usage: rpeft lora show --adapter ADAPTER [--against ADAPTER]'
          o.on('--adapter ADAPTER', 'LoRA adapter (directory or Hugging Face id)') do |v|
            options[:adapter] = v
          end
          o.on('--against ADAPTER', 'Show only what differs from this earlier adapter') do |v|
            options[:against] = v
          end
        end
      end

      def required_options
        %i(adapter)
      end

      def execute(options)
        adapter = LoRA::Adapter.load(options[:adapter])
        lines = options[:against] ? differences(LoRA::Adapter.load(options[:against]), adapter) : records(adapter)
        width = lines.map { |label, _| label.size }.max

        lines.each do |label, text|
          @out.puts "#{"#{label}:".ljust(width + 1)}  #{one_line(text).gsub("\t", '\\t')}"
        end
        @out.puts 'No difference in what the adapters record' if lines.empty?
        0
      end

      def records(adapter)
        values = LoRA::Provenance.values(adapter)
        lines = values.reject { |name, value| value.nil? || name == 'earlier_runs' }.map { |name, value| [label(name), text(rounded(name, value))] }
        Array(values['earlier_runs']).each do |run|
          lines << ['Earlier run', earlier_run(run)]
        end
        Array(adapter.metadata['evaluations']).each do |evaluation|
          lines << ['Evaluated', evaluation(evaluation, values)] if evaluation.is_a?(Hash)
        end
        missing = EXPECTED - values.keys
        lines << ['Not recorded', "#{missing.map { |name| in_sentence(name) }.join(', ')}#{hint(missing)}"] unless missing.empty?
        lines
      end

      def hint(missing)
        ' (training with --provenance records what tells of the datasets)' if missing.include?('dataset_sha256')
      end

      def differences(earlier, later)
        before, after = [earlier, later].map { |adapter| LoRA::Provenance.values(adapter) }

        later.differences(earlier).keys.flat_map { |name|
          next run_differences(before[name], after[name]) if name == 'earlier_runs' && before.key?(name) && after.key?(name)

          [[label(name), change(before, after) { |values| side(name, values) }]]
        }
      end

      # Run by run, as two may have the same data and differ in a setting.
      def run_differences(before, after)
        Array.new([before.size, after.size].max) { |index|
          runs = [before[index], after[index]]
          next if runs.first == runs.last

          text = if runs.all? { |run| run.is_a?(Hash) && !run.empty? }
            changed = runs.first.keys | runs.last.keys
            changed.reject! do |name|
              runs.all? { |run| run.key?(name) } && runs.first[name] == runs.last[name]
            end
            changed.map { |name| "#{in_sentence(name)} #{change(*runs) { |run| side(name, run) }}" }.join(', ')
          else
            change(*runs) { |run| run.nil? ? 'none' : earlier_run(run) }
          end
          ["Earlier run #{index + 1}", text]
        }.compact
      end

      def change(before, after, &block)
        [before, after].map(&block).join(' -> ')
      end

      def side(name, values)
        return 'not recorded' unless values.key?(name)

        value = values[name]
        return value.empty? ? 'none' : value.map { |run| earlier_run(run) }.join('; ') if name == 'earlier_runs'

        name.end_with?('_sha256', '_revision') ? abbreviated(value) : text(rounded(name, value))
      end

      def label(name)
        LABELS.fetch(name) { name.tr('_', ' ').capitalize }
      end

      def rounded(name, value)
        name.end_with?('_loss') && value.is_a?(Float) ? value.round(4) : value
      end

      def in_sentence(name)
        label(name).sub(/\A[A-Z](?=[a-z])/, &:downcase)
      end

      def text(value)
        case value
        when nil then 'none'
        when Array then value.join(', ')
        else value.to_s
        end
      end

      def abbreviated(value)
        text(value)[0, ABBREVIATED]
      end

      def earlier_run(run)
        return 'not recorded' unless run.is_a?(Hash) && !run.empty?

        [
          dataset(run), count(run['examples'], 'example'), count(run['epochs'], 'epoch'),
          ("SHA-256 #{abbreviated(run['dataset_sha256'])}" if run['dataset_sha256'])
        ].compact.join(', ')
      end

      def dataset(entry)
        entry['dataset'] || (entry.key?('dataset') ? 'a dataset without a file name' : 'a dataset not recorded')
      end

      def count(number, noun)
        "#{number} #{noun}#{'s' unless number == 1}" if number
      end

      def evaluation(entry, values)
        passed, baseline, examples = entry.values_at('passed', 'baseline_passed', 'examples')
        [
          "#{share(passed, examples)} on #{dataset(entry)}", "base model #{share(baseline, examples)}",
          entry['scorer'] == 'custom' ? 'a scorer of its own' : entry['scorer'], other_base_model(entry, values),
          ("SHA-256 #{abbreviated(entry['dataset_sha256'])}" if entry['dataset_sha256']), entry['evaluated_at'].to_s[0, 10]
        ].compact.join(', ')
      end

      # When it is not known to be the one the adapter was trained on.
      def other_base_model(entry, values)
        name, revision = entry.values_at('base_model', 'base_model_revision')
        trained = values['base_model']
        return (Arguments.hub_id?(trained) ? 'with a base model from a directory' : nil) if name.nil?
        return if name == trained && (revision == values['base_model_revision'] || revision.nil? || values['base_model_revision'].nil?)

        "with base model #{name}#{" at #{abbreviated(revision)}" if revision}"
      end

      def share(passed, examples)
        return "#{passed}/#{examples}" unless passed.is_a?(Integer) && examples.is_a?(Integer) && examples.positive?

        "#{passed}/#{examples} (#{(passed * 100.0 / examples).round}%)"
      end
    end
  end
end
