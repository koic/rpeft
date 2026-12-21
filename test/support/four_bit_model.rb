# frozen_string_literal: true

# On a CPU with AVX512-BF16, bitsandbytes repacks a 4-bit layer the first time it runs outside training, which needs
# the layer's outputs to be a multiple of 32 and its inputs to fill a block of 64. The tiny test models are narrower,
# so a 4-bit test that generates or evaluates runs on a copy of the same architecture and tokenizer at that width,
# its weights as random as theirs.
module FourBitModel
  WIDTH = {hidden_size: 64, intermediate_size: 128, num_attention_heads: 2, num_key_value_heads: 2, head_dim: 32}.freeze

  private

  def wide_enough_for_4_bit(model)
    RPEFT.check

    transformers = PyCall.import_module('transformers')
    path = File.join(@workdir, "#{File.basename(model)}-4-bit")
    config = transformers.AutoConfig.from_pretrained(model)

    WIDTH.each do |name, value|
      PyCall.setattr(config, name, value)
    end

    wide = transformers.AutoModelForCausalLM.from_config(config)

    # The tiny Llama's config holds a pad_token_id of -1, which a generation config built from it refuses to save.
    wide.generation_config = transformers.GenerationConfig.from_pretrained(model)
    wide.save_pretrained(path)
    transformers.AutoTokenizer.from_pretrained(model).save_pretrained(path)

    path
  end
end
