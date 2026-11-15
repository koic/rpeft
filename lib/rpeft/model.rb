# frozen_string_literal: true

require 'json'
require 'time'

module RPEFT
  # A full model: either a local directory (typically the result of merging a LoRA adapter)
  # or a Hugging Face Hub model id.
  class Model
    METADATA_FILE = 'rpeft_metadata.json'
    MODEL_CARD_FILE = 'README.md'
    # Not config.json: it is a common name outside model directories, and a mistyped save destination
    # holding one would otherwise be deleted.
    REPLACE_MARKERS = [METADATA_FILE].freeze
    # Far more than RPEFT writes, so a larger file, or a link to one, is not read whole to find that out.
    MAX_METADATA_BYTES = 1024 * 1024

    attr_reader :path, :base_model

    # Marks dir as a merged model saved by RPEFT, which is what lets a later #save replace it.
    # The dataset format is the adapter's, which decides how a runtime such as Ollama should prompt the model.
    def self.write_metadata(dir, base_model:, dataset_format: nil)
      metadata = {
        'schema_version' => 1,
        'rpeft_version' => VERSION,
        'kind' => 'merged_model',
        'base_model' => base_model,
        'dataset_format' => dataset_format,
        'created_at' => Time.now.iso8601
      }
      File.write(File.join(dir, METADATA_FILE), "#{JSON.pretty_generate(metadata)}\n")
    end

    # Writes the model card the Hugging Face Hub shows for the model, with the metadata that links it to
    # its base model. A merged LoRA is a fine-tune of its base in the Hub's terms; "merge" there means
    # a blend of several models. A base model that is a local path is left out: it names nothing on the Hub
    # and would publish a path of this machine. The license is the base model's to state, so it is written
    # only when the caller gives one.
    def self.write_model_card(dir, base_model:, license: nil)
      hub_base_model = base_model if Arguments.hub_id?(base_model)
      front_matter = {
        'base_model' => hub_base_model,
        'base_model_relation' => hub_base_model && 'finetune',
        'library_name' => 'transformers',
        'pipeline_tag' => 'text-generation',
        'license' => license,
        'tags' => %w(lora rpeft)
      }.compact
      origin = hub_base_model ? "[#{hub_base_model}](https://huggingface.co/#{hub_base_model})" : 'its base model'
      card = <<~MARKDOWN
        ---
        #{front_matter.map { |key, value| "#{key}: #{JSON.generate(value)}" }.join("\n")}
        ---

        # #{File.basename(dir)}

        This model is #{origin} with a LoRA adapter merged into it by [RPEFT](https://github.com/koic/rpeft).
      MARKDOWN
      path = File.join(dir, MODEL_CARD_FILE)
      # A model merged here before may have left anything under this name. Writing through a link, or into a file
      # that is a hard link, would put the card over another file as well, so the name itself is replaced.
      File.delete(path) if File.symlink?(path) || File.file?(path)
      File.write(path, card)
    end

    def initialize(path:, base_model: nil)
      path = Arguments.path(path, 'path')
      # A Hub id such as "Qwen/Qwen2.5-Coder-0.5B" must stay verbatim; only real local directories are expanded.
      @path = File.directory?(path) ? File.expand_path(path) : path
      @base_model = base_model
    end

    def save(dest)
      @path = Directory.move(@path, Arguments.path(dest, 'dest'), replace_markers: REPLACE_MARKERS)
      self
    end

    # Uploads the model to a Hugging Face Hub repository, private unless private: false, and returns its URL.
    def push_to_hub(repo_id, private: true)
      Hub.push(path, repo_id, private: private)
    end

    # Writes the model to a single GGUF file for llama.cpp, Ollama, and other local runtimes, and returns its path.
    # chat_template: false leaves out the chat template, for a model fine-tuned on plain text.
    # See GGUF for the quantize: types and how the llama.cpp tools are found.
    def export_gguf(output, quantize: :q8_0, chat_template: true, llama_cpp: nil, llama_quantize: nil)
      GGUF.export(
        path, output, quantize: quantize, chat_template: chat_template, llama_cpp: llama_cpp, llama_quantize: llama_quantize
      )
    end

    # Registers the model with Ollama under name, through a GGUF file and a Modelfile, and returns the name.
    # How Ollama prompts the model follows the dataset format recorded at merge; for a model without that record,
    # chat_template: says whether the model's chat template shapes its prompts. See Ollama for the rest.
    # A model Ollama already has under name is replaced only with replace: true.
    def export_to_ollama(name, chat_template: nil, quantize: :q8_0, llama_cpp: nil, llama_quantize: nil, ollama: nil, output_dir: nil, replace: false)
      Ollama.export(
        path, name,
        dataset_format: dataset_format, chat_template: chat_template, quantize: quantize,
        llama_cpp: llama_cpp, llama_quantize: llama_quantize, ollama: ollama, output_dir: output_dir, replace: replace
      )
    end

    # Generates a completion for the prompt. Decoding is greedy (and thus deterministic for a given model and prompt)
    # unless temperature or top_p turns sampling on. quantization: :nf4 loads the model in 4-bit, as LoRA.train does.
    # A block, if given, is called with each piece of the completion as it is written, and the whole is still returned.
    # An exception it raises ends the generation and is raised from here, as Ctrl-C does at the next token.
    def generate(prompt, max_new_tokens: 64, device: :auto, temperature: nil, top_p: nil, seed: nil, quantization: nil, &on_text)
      Generation.run(
        model: path,
        prompt: prompt,
        max_new_tokens: max_new_tokens,
        device: device,
        temperature: temperature,
        top_p: top_p,
        seed: seed,
        quantization: quantization,
        &on_text
      )
    end

    # Loads the model once for many generations: returns a LoadedModel, or yields it and closes it when the block ends,
    # returning the block's value. quantization: loads the model in 4-bit, as #generate does. See LoadedModel.
    def open(device: :auto, quantization: nil, &block)
      Quantization.validate(quantization)

      LoadedModel.open(Generation.loading_for(model: path, device: Device.validate(device), quantization: quantization), &block)
    end

    # Continues a chat transcript and returns the assistant's reply. The transcript is
    # rendered with the model's own chat template, which is what a model fine-tuned on
    # chat-format data expects to see. A block is given the reply as it is written, as by #generate.
    def chat(messages, max_new_tokens: 64, device: :auto, temperature: nil, top_p: nil, seed: nil, quantization: nil, &on_text)
      Generation.run(
        model: path,
        messages: messages,
        max_new_tokens: max_new_tokens,
        device: device,
        temperature: temperature,
        top_p: top_p,
        seed: seed,
        quantization: quantization,
        &on_text
      )
    end

    # @api private
    #
    # The format of the dataset the adapter was trained on, recorded by a merge with RPEFT 0.8.0 or later; nil for
    # a Hub id, an older merge, an adapter that recorded none, such as one from plain PEFT, or any other directory.
    # A metadata file of another shape counts as no record rather than failing the export.
    def dataset_format
      file = File.join(path, METADATA_FILE)
      return nil unless File.file?(file)

      content = File.open(file) { |io| io.read(MAX_METADATA_BYTES + 1) } || +''
      raise ModelLoadError, "#{file} is too large to be RPEFT metadata" if content.bytesize > MAX_METADATA_BYTES

      metadata = JSON.parse(content.force_encoding(Encoding::UTF_8))
      metadata['dataset_format'] if metadata.is_a?(Hash)
    rescue JSON::ParserError
      nil
    rescue SystemCallError => e
      raise ModelLoadError, "could not read #{file}: #{e.message}"
    end
  end
end
