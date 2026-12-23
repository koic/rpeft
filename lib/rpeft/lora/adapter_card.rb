# frozen_string_literal: true

module RPEFT
  module LoRA
    # The model card of an adapter RPEFT trained, in place of the template PEFT writes. It says how the adapter was trained
    # from the settings in its metadata that describe the adapter, and leaves out those about the data and the machine, such
    # as the dataset's file name, the device, and the losses, which the metadata file keeps.
    module AdapterCard
      module_function

      def write(dir, metadata)
        base_model = ModelCard.hub_base_model(metadata['base_model'])
        front_matter = {
          'base_model' => base_model,
          'base_model_relation' => base_model && 'adapter',
          'library_name' => 'peft',
          'pipeline_tag' => 'text-generation',
          'tags' => %w(lora rpeft)
        }
        ModelCard.write(dir, front_matter: front_matter, body: body(base_model, metadata))
      end

      # The examples load the directory they are run in, that of a download of the repository: the directory's name when it
      # was trained is neither where it ends up nor safe to put into code.
      def body(base_model, metadata)
        origin = base_model ? "[#{base_model}](https://huggingface.co/#{base_model})" : 'its base model'
        chat = metadata.dig('training', 'dataset_format') == 'messages'
        <<~MARKDOWN
          # LoRA adapter for #{base_model || 'a base model'}

          A LoRA adapter for #{origin}, trained with [RPEFT](https://github.com/koic/rpeft) #{metadata['rpeft_version']}.

          ## Training

          | Setting | Value |
          | ------- | ----- |
          #{settings(metadata).map { |setting, value| "| #{setting} | #{value} |" }.join("\n")}

          ## Usage

          From the directory of a download of this repository, with RPEFT:

          ```ruby
          adapter = RPEFT::LoRA::Adapter.load('.')
          #{chat ? "adapter.chat([{role: 'user', content: 'Hello'}])" : "adapter.generate('Hello')"}
          ```

          Or with PEFT, which loads the base model this adapter names:

          ```python
          #{python_example(metadata.dig('training', 'quantization'))}
          ```
        MARKDOWN
      end

      # RPEFT loads the base model of an adapter trained in 4-bit in 4-bit again, from its metadata; PEFT reads only
      # adapter_config.json, so the example asks for it.
      def python_example(quantization)
        return "from peft import AutoPeftModelForCausalLM\n\nmodel = AutoPeftModelForCausalLM.from_pretrained(\".\")" unless quantization

        <<~PYTHON.chomp
          from peft import AutoPeftModelForCausalLM
          from transformers import BitsAndBytesConfig

          quantization_config = BitsAndBytesConfig(
              load_in_4bit=True, bnb_4bit_quant_type="#{quantization}", bnb_4bit_use_double_quant=True
          )
          model = AutoPeftModelForCausalLM.from_pretrained(".", quantization_config=quantization_config)
        PYTHON
      end

      def settings(metadata)
        lora = metadata['lora'] || {}
        training = metadata['training'] || {}
        quantization = training['quantization']
        {
          'Method' => quantization ? "QLoRA, the base model loaded in #{quantization}" : 'LoRA',
          'Rank' => lora['rank'],
          'Alpha' => lora['alpha'],
          'Dropout' => lora['dropout'],
          'Target modules' => Array(lora['target_modules']).map { |name| "`#{name}`" }.join(', '),
          'Continued from an earlier adapter' => (training['continued'] ? 'yes' : nil),
          'Epochs' => training['epochs'],
          'Batch size' => training['batch_size'],
          'Gradient accumulation steps' => training['gradient_accumulation_steps'],
          'Learning rate' => training['learning_rate'],
          'Seed' => training['seed'],
          'Max length' => training['max_length'],
          'Dataset format' => training['dataset_format'],
          'Trained on the prompt' => (training['train_on_prompt'] ? 'yes' : 'no')
        }.reject { |_, value| value.nil? || value == '' }
      end
    end
  end
end
