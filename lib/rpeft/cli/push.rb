# frozen_string_literal: true

module RPEFT
  module CLI
    # @api private
    class Push < Command
      REQUIRED_OPTIONS = %i(repo).freeze

      private

      def option_parser(options)
        OptionParser.new do |o|
          o.banner = 'Usage: rpeft push (--adapter DIR | --model DIR) --repo USER/NAME [options]'
          o.on('--adapter DIR', 'LoRA adapter directory to upload') do |v|
            options[:adapter] = v
          end
          o.on('--model DIR', 'Model directory to upload, such as a merged model') do |v|
            options[:model] = v
          end
          o.on('--repo USER/NAME', 'Hugging Face Hub repository to upload to') do |v|
            options[:repo] = v
          end
          o.on('--public', 'Make the repository public (default: private)') do
            options[:public] = true
          end
          o.on('--provenance', 'Upload what the adapter records of its datasets, earlier runs, and scores too') do
            options[:provenance] = true
          end
        end
      end

      def required_options
        REQUIRED_OPTIONS
      end

      def usage_violation(options)
        return 'give exactly one of --adapter and --model' unless options.key?(:adapter) ^ options.key?(:model)

        '--provenance is of an adapter, not of --model' if options[:provenance] && options[:model]
      end

      def execute(options)
        # Adapter.load would take a Hub id and download it.
        if options[:adapter] && !File.directory?(options[:adapter])
          raise ConfigurationError, "nothing to push: #{options[:adapter]} is not a local directory"
        end

        artifact = options[:adapter] ? LoRA::Adapter.load(options[:adapter]) : Model.new(path: options[:model])
        private = !options[:public]
        url = artifact.push_to_hub(options[:repo], private: private, **(options[:provenance] ? {provenance: true} : {}))

        @out.puts "Pushed to #{printable(url)} (#{private ? 'private' : 'public'})"
        0
      end
    end
  end
end
