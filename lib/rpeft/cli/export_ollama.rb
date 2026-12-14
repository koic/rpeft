# frozen_string_literal: true

module RPEFT
  module CLI
    # @api private
    class ExportOllama < Command
      REQUIRED_OPTIONS = %i(model name).freeze

      # A bare `ollama run` would invite bare questions, which a model trained on text was never asked.
      USAGES = {
        chat: 'Chat with it: ollama run %s',
        instruction: "Give it an instruction: ollama run %s 'INSTRUCTION'",
        as_trained: "Prompt it as in its training data: ollama run %s 'PROMPT'"
      }.freeze

      private

      def option_parser(options)
        OptionParser.new do |o|
          o.banner = 'Usage: rpeft export ollama --model DIR --name NAME [options]'
          o.on('--model DIR', 'Model directory to register, such as a merged model') do |v|
            options[:model] = v
          end
          o.on('--name NAME', 'Name to register the model under in Ollama') do |v|
            options[:name] = v
          end
          o.on('--[no-]chat-template', 'Prompt the model through its chat template, or pass prompts through as is ' \
                                       '(default: by the dataset format recorded at merge)') do |v|
            options[:chat_template] = v
          end
          o.on('--quantize TYPE', "#{GGUF::TYPES.join(', ')}, in any case (default: q8_0)") do |v|
            type = v.downcase.to_sym
            raise OptionParser::InvalidArgument, v unless GGUF::TYPES.include?(type)

            options[:quantize] = type
          end
          o.on('--llama-cpp DIR', 'llama.cpp checkout holding convert_hf_to_gguf.py (default: $LLAMA_CPP_DIR)') do |v|
            options[:llama_cpp] = v
          end
          o.on('--llama-quantize PATH', 'llama-quantize executable for q6_k, q5_k_m, and q4_k_m (default: from PATH)') do |v|
            options[:llama_quantize] = v
          end
          o.on('--ollama PATH', 'ollama executable (default: from PATH)') do |v|
            options[:ollama] = v
          end
          o.on('--output-dir DIR', 'Keep the GGUF file and Modelfile in this new or empty directory') do |v|
            options[:output_dir] = v
          end
          o.on('--replace', 'Replace a model Ollama already has under the name') do
            options[:replace] = true
          end
        end
      end

      def required_options
        REQUIRED_OPTIONS
      end

      def execute(options)
        export_options = options.slice(:chat_template, :quantize, :llama_cpp, :llama_quantize, :ollama, :output_dir, :replace)
        model = Model.new(path: options[:model])
        name = printable(model.export_to_ollama(options[:name], **export_options))

        @out.puts "Registered with Ollama as #{name}"
        @out.puts format(USAGES.fetch(Ollama.prompt_style(model.dataset_format, options[:chat_template])), name)
        0
      end
    end
  end
end
