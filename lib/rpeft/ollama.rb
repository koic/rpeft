# frozen_string_literal: true

module RPEFT
  # Registers a model with Ollama: a GGUF export, a Modelfile that prompts the model the way it was trained,
  # and `ollama create`.
  #
  # The Modelfile is where a mistake would pass unnoticed, answering badly rather than failing, so it follows the
  # dataset format the model was trained on:
  #
  # - text: the prompt passes through as is, and the GGUF file leaves out the chat template, which Ollama would
  #   otherwise wrap every prompt in
  # - instruction: the prompt is put under the headings the dataset trained on, so `ollama run` takes the bare
  #   instruction
  # - messages: the chat template shapes the prompt, and the token that ends a turn in it stops generation
  #
  # In each, the most likely token is taken at every step, as RPEFT does unless told otherwise: Ollama samples by default,
  # and would answer the same question differently from one time to the next.
  module Ollama
    EXECUTABLE = 'ollama'

    # What `ollama create` accepts, as checked against Ollama 0.33.1: a model, optionally after a namespace, itself
    # optionally after a host with a port, and an optional tag. A name failing here would otherwise fail only after
    # the export, and no part may start with "-", which the command would read as an option.
    NAME_PART = '[A-Za-z0-9_]'
    NAME = %r{
      \A
      (?:#{NAME_PART}[\w.-]*(?::\d+)?/#{NAME_PART}[\w-]{0,79}/ | #{NAME_PART}[\w-]{0,79}/)?
      #{NAME_PART}[\w.-]{0,79}
      (?::#{NAME_PART}[\w.-]{0,79})?
      \z
    }x

    # Kept in step with the prompt Dataset builds from instruction records without an input.
    INSTRUCTION_TEMPLATE = "### Instruction:\n{{ .Prompt }}\n\n### Response:\n"
    # By prompt style; a chat is left to the chat template in the GGUF file.
    TEMPLATES = {instruction: INSTRUCTION_TEMPLATE, as_trained: '{{ .Prompt }}'}.freeze
    STYLES = {'text' => :as_trained, 'instruction' => :instruction, 'messages' => :chat}.freeze

    class << self
      # Every check that needs no tool comes first, then the ones that ask Ollama and the backend, and the export last,
      # so a mistake fails before minutes of conversion rather than after.
      def export(model_dir, name, dataset_format:, chat_template:, quantize:, llama_cpp:, llama_quantize:, ollama:, output_dir:, replace:)
        raise ConfigurationError, "Ollama export needs a local model directory, got #{model_dir.inspect}" unless File.directory?(model_dir.to_s)

        name = model_name(name)
        raise ConfigurationError, "replace must be true or false, got #{replace.inspect}" unless [true, false].include?(replace)

        style = prompt_style(dataset_format, chat_template)
        options = {quantize: quantize, chat_template: style == :chat, llama_cpp: llama_cpp, llama_quantize: llama_quantize}
        _, model_dir, = GGUF.check(model_dir, **options)
        output_dir = output_directory(output_dir)
        executable = executable_path(ollama)
        check_name_in_ollama(executable, name, replace)

        modelfile = modelfile(TEMPLATES[style], style == :chat ? end_of_turn(model_dir) : nil)
        FileUtils.mkdir_p(output_dir) if output_dir

        # In a directory of its own even when the files are kept, so that nothing another process puts in output_dir
        # during the conversion is followed, overwritten, or registered. It is next to the model, on its disk rather
        # than the system's temporary one: the export stages a full-size intermediate for the K-quant types.
        Directory.staging('.rpeft-ollama-', File.dirname(model_dir)) do |dir|
          gguf = GGUF.export(model_dir, File.join(dir, 'model.gguf'), **options)
          path = File.join(dir, 'Modelfile')
          File.write(path, modelfile)
          # Again, as the name may have been taken during the conversion.
          check_name_in_ollama(executable, name, replace)
          GGUF.run([executable, 'create', name, '-f', path], 'ollama create')
          keep([gguf, path], output_dir, name) if output_dir
        end

        name
      rescue SystemCallError => e
        raise ExportError, "Ollama export of #{model_dir} failed: #{e.message}"
      end

      # Asks a model that Ollama runs the examples of a dataset, as an application would, and scores its answers, which are
      # those of what is shipped: merged, quantized, and prompted by the template it was registered with. dataset, scorer:,
      # max_new_tokens:, limit:, and the block are as for LoRA::Adapter#evaluate.
      # The questions go to the server at host:, or OLLAMA_HOST, or this machine, and Python is not used.
      # Returns an Ollama::Evaluation.
      def evaluate(name, dataset, scorer: nil, max_new_tokens: 256, limit: nil, host: nil, &on_example)
        name = model_name(name)
        scorer = RPEFT::Evaluation.scorer(scorer)
        RPEFT::Evaluation.validate(max_new_tokens, limit)
        # Only now, as nothing else in the gem speaks HTTP.
        require 'net/http'
        address = Client.address(host)
        evaluation_dataset = Dataset.coerce(dataset, limit: limit)

        begin
          RPEFT::Evaluation.check_format(evaluation_dataset, nil)

          Evaluation::Run.new(
            name, evaluation_dataset,
            scorer: scorer, max_new_tokens: max_new_tokens, limit: limit, client: Client.new(address)
          ).call(&on_example)
        ensure
          evaluation_dataset.discard unless evaluation_dataset.equal?(dataset)
        end
      end

      # @api private
      #
      # How a model registered with these choices takes its prompts: :chat, :instruction, or :as_trained.
      # An explicit chat_template: false always passes prompts through, whatever the model was trained on.
      def prompt_style(dataset_format, chat_template)
        return chat_template ? :chat : :as_trained if [true, false].include?(chat_template)
        raise ConfigurationError, "chat_template must be true, false, or nil, got #{chat_template.inspect}" unless chat_template.nil?

        STYLES.fetch(dataset_format) do
          raise ConfigurationError, 'the model records no dataset format to prompt it by, as when it was merged before RPEFT 0.8.0; ' \
                                    'pass chat_template: true if its chat template shapes its prompts, or false to pass prompts through as is'
        end
      end

      # The ollama executable found on PATH, for rpeft doctor.
      def tools(env: ENV)
        {'ollama' => find_executable(env)}
      end

      private

      def model_name(name)
        return name if name.is_a?(String) && NAME.match?(name)

        raise ConfigurationError, "name must be an Ollama model name such as \"ruby-model\" or \"you/ruby-model:latest\", got #{name.inspect}"
      end

      def end_of_turn(model_dir)
        info = RPEFT.backend.chat_format('model' => File.expand_path(model_dir))
        unless info['chat_template']
          raise ConfigurationError, "#{model_dir} has no chat template, so Ollama cannot shape a chat the way it was trained on; " \
                                    'pass chat_template: false to pass prompts through as is'
        end

        token = info['end_of_turn']

        # Written between quotes in the Modelfile, so a token that would need escaping there is left to the GGUF file's own end of sequence.
        token if token.is_a?(String) && token.match?(/\A[^"\\[:cntrl:]]+\z/)
      end

      def modelfile(template, stop)
        lines = ['FROM ./model.gguf']
        lines << %(TEMPLATE """#{template}""") if template
        lines << %(PARAMETER stop "#{stop}") if stop
        lines << 'PARAMETER temperature 0'

        "#{lines.join("\n")}\n"
      end

      def executable_path(ollama)
        if ollama
          path = File.expand_path(Arguments.path(ollama, 'ollama'))
          return path if File.file?(path) && File.executable?(path)

          raise DependencyError, "#{path} is not an executable #{EXECUTABLE}"
        end

        find_executable(ENV) || raise(DependencyError, "#{EXECUTABLE} not found on PATH; install Ollama (https://ollama.com) or pass ollama:")
      end

      def find_executable(env)
        env.fetch('PATH', '').split(File::PATH_SEPARATOR).reject(&:empty?).map { |dir| File.join(dir, EXECUTABLE) }.find { |path|
          File.file?(path) && File.executable?(path)
        }
      end

      def output_directory(output_dir)
        return nil if output_dir.nil?

        dir = File.expand_path(Arguments.path(output_dir, 'output_dir'))
        # File.exist? is false for a link whose target is missing, which writing would follow.
        return dir if !File.exist?(dir) && !File.symlink?(dir)
        return dir if File.directory?(dir) && !File.symlink?(dir) && Dir.empty?(dir)

        raise ConfigurationError, "output_dir #{dir} already exists and is not an empty directory; remove it or choose another path"
      end

      # `ollama create` replaces a model of the same name, which may be one pulled from the registry.
      # It is also the first question to the Ollama server, asked even when replacing, so a server out of reach fails
      # here rather than after the export.
      def check_name_in_ollama(executable, name, replace)
        output, exists = GGUF.runner.call([executable, 'show', name], {})
        return if exists && replace
        if exists
          raise ConfigurationError, "Ollama already has a model named #{name}; pass replace: true to replace it, or choose another name"
        end
        return if output.to_s.include?('not found')

        raise DependencyError, "ollama show failed; is the Ollama server running?\n#{output.to_s.lines.last(5).join}"
      rescue SystemCallError => e
        raise DependencyError, "could not run ollama show (#{executable}): #{e.message}"
      end

      # Ollama has its own copy of the GGUF file by now, so these are for the caller alone.
      def keep(files, output_dir, name)
        files.each do |file|
          GGUF.publish(file, File.join(output_dir, File.basename(file)))
        end
      rescue Error, SystemCallError => e
        raise ExportError, "registered #{name} with Ollama, but could not keep its files in #{output_dir}: #{e.message}"
      end
    end
  end
end

require_relative 'ollama/client'
require_relative 'ollama/evaluation'
