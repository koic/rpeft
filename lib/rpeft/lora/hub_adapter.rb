# frozen_string_literal: true

module RPEFT
  module LoRA
    # @api private
    #
    # Loads an adapter from the Hugging Face Hub, where anyone may have put it. Its config, its safetensors weights, and
    # RPEFT's metadata are copied into a directory of their own and checked before anything loads them; nothing else in
    # the repository is taken. The base model it names gets the trust a Hub id given to Model.new does.
    module HubAdapter
      # What PEFT calls plain LoRA, DoRA included. The other types it knows were never tried here.
      PEFT_TYPE = 'LORA'

      module_function

      # Whether path is the id of a repository rather than a path. A name whose first part is here is a mistyped path:
      # taken for an owner, it would load the adapter of a stranger who happens to be called that.
      def id?(path)
        path.match?(Hub::REPO_ID) && !File.exist?(path) && !File.exist?(path[%r|\A[^/]+|])
      end

      def load(repo_id, base_model:, revision:)
        dir = Directory.temporary('rpeft-adapter-')
        RPEFT.backend.download_adapter('repo_id' => repo_id, 'revision' => revision, 'output_dir' => dir)
        check_config(repo_id, dir)
        check_base_model(repo_id, dir) unless base_model

        adapter = Adapter.load_directory(dir, base_model, base_from_hub: base_model.nil?)
        # Otherwise checked only as the adapter generates, and not at all as it is merged.
        adapter.check_quantization
        loaded = adapter
      ensure
        Directory.discard(dir) if dir && !loaded
      end

      def check_config(repo_id, dir)
        config = read(dir, Adapter::PEFT_CONFIG_FILE)
        unless config['peft_type'] == PEFT_TYPE
          raise ModelLoadError, "#{repo_id} is not a LoRA adapter: its peft_type is #{config['peft_type'].inspect}"
        end
        # With it, PEFT imports the module the config names.
        raise ModelLoadError, "#{repo_id} sets megatron_config, which RPEFT does not load from the Hub" if config['megatron_config']
      end

      def check_base_model(repo_id, dir)
        recorded = read(dir, Adapter::PEFT_CONFIG_FILE)['base_model_name_or_path']
        if File.file?(File.join(dir, Adapter::METADATA_FILE))
          loaded = read(dir, Adapter::METADATA_FILE)['base_model']
          # RPEFT loads the one, and the page on the Hub shows the other.
          if loaded != recorded
            raise ModelLoadError, "#{repo_id} names two base models, #{loaded.inspect} and #{recorded.inspect}; pass base_model: to choose"
          end
        end
        return if recorded.nil? || Arguments.hub_id?(recorded)

        raise ModelLoadError, "#{repo_id} names the base model #{recorded.inspect}, which is a path rather than a Hugging Face Hub id, " \
                              'or a directory here; pass base_model: (or --model to the CLI) to choose one'
      end

      def read(dir, name)
        Adapter.parse_json_object(File.join(dir, name))
      end
    end
  end
end
