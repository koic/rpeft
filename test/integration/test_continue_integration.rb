# frozen_string_literal: true

require 'test_helper'

# Trains adapters of tiny models further for real, on CPU; see test_lora_integration.rb for what the environment needs.
class TestContinueIntegration < Minitest::Test
  include FourBitModel

  TINY_LLAMA = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
  TINY_QWEN2 = 'trl-internal-testing/tiny-Qwen2ForCausalLM-2.5'
  IM_END = 151_645
  TEXT = [{text: 'Ruby is a language for programmer happiness.'}, {text: 'Matz made it in Japan.'}].freeze
  MESSAGES = [{messages: [{role: 'user', content: 'What is Ruby?'}, {role: 'assistant', content: 'A language.'}]}].freeze
  RUN = {batch_size: 1, max_length: 64, device: :cpu}.freeze

  def setup
    skip('set RPEFT_INTEGRATION=1 to run integration tests') unless ENV['RPEFT_INTEGRATION'] == '1'

    RPEFT.backend = nil
    RPEFT.check
    @workdir = File.realpath(Dir.mktmpdir('rpeft_integration'))
    define_python_helpers
  end

  def teardown
    RPEFT.backend = nil
    FileUtils.remove_entry(@workdir) if @workdir
  end

  def test_starts_from_the_adapter_and_leaves_it_as_it_is
    [{}, {target_modules: %w(q_proj embed_tokens)}].each do |options|
      source = train(TINY_LLAMA, **options)
      before = contents(source)
      base = logits(TINY_LLAMA)
      trained = logits(TINY_LLAMA, source)

      assert_operator difference(base, trained), :>, 1e-2, options.inspect
      # Too small a learning rate to move a weight, so what is saved is what the run began from.
      started = further(source, learning_rate: 1e-12)

      assert_operator difference(trained, logits(TINY_LLAMA, started)), :<, 1e-5, options.inspect
      assert_operator difference(trained, logits(TINY_LLAMA, further(source, learning_rate: 1e-2))), :>, 1e-3, options.inspect
      assert_equal before, contents(source)
      assert_equal source.metadata['lora'], started.metadata['lora']
    end
  end

  def test_the_new_adapter_merges_and_generates
    adapter = further(train(TINY_LLAMA))
    model = adapter.merge(output_dir: File.join(@workdir, 'merged'))

    assert_operator difference(logits(TINY_LLAMA, adapter), logits(model.path)), :<, 1e-3
    assert_instance_of String, adapter.generate('Ruby is', max_new_tokens: 4, device: :cpu)
  end

  def test_an_interrupted_run_resumes_from_its_checkpoint
    source = train(TINY_LLAMA)
    whole = further(source, epochs: 2, checkpoints: true)
    output = File.join(@workdir, 'resumed')
    assert_raises(ArgumentError) do
      source.train(dataset: TEXT * 5, eval_dataset: TEXT, output_dir: output, epochs: 2, checkpoints: true, **RUN) { |progress| raise ArgumentError if progress.eval_loss }
    end
    first = Dir.glob(File.join(output, '.trainer', 'checkpoint-*'))
    resumed = source.train(dataset: TEXT * 5, eval_dataset: TEXT, output_dir: output, epochs: 2, checkpoints: true, resume: true, **RUN)
    whole = source.train(dataset: TEXT * 5, eval_dataset: TEXT, output_dir: whole.path, epochs: 2, **RUN)

    assert_equal(['checkpoint-10'], first.map { |path| File.basename(path) })
    assert_operator difference(logits(TINY_LLAMA, whole), logits(TINY_LLAMA, resumed)), :<, 1e-5
  end

  def test_a_model_whose_layers_peft_wraps_the_other_way_round
    model = PyCall.eval('rpeft_test_gpt2').call(File.join(@workdir, 'gpt2'), TINY_LLAMA)
    source = train(model.to_s)

    assert config_of(source)['fan_in_fan_out']
    assert_operator difference(logits(model.to_s, source), logits(model.to_s, further(source, learning_rate: 1e-12))), :<, 1e-5
    rewrite_config(source, 'fan_in_fan_out' => false)
    assert_match(/config sets fan_in_fan_out to something/, refusal(source))
  end

  def test_the_base_model_loads_in_4_bit_again
    skip('install bitsandbytes to run the quantization tests') unless PyCall.import_module('importlib.util').find_spec('bitsandbytes')

    adapter = further(train(wide_enough_for_4_bit(TINY_LLAMA), quantization: :nf4))

    assert_equal ['nf4', true], adapter.metadata['training'].values_at('quantization', 'gradient_checkpointing')
  end

  def test_nothing_but_the_settings_comes_from_the_config
    copy = File.join(@workdir, 'copy')
    PyCall.eval('rpeft_test_copy').call(TINY_LLAMA, copy)
    source = train(TINY_LLAMA)
    rewrite_config(source, 'auto_mapping' => {'parent_library' => '/Users/marker'}, 'revision' => 'marker', 'some_new_field' => nil)
    adapter = RPEFT::LoRA::Adapter.load(source.path, base_model: copy).train(dataset: TEXT, output_dir: output, **RUN)
    files = contents(adapter)

    refute(files.values.any? { |content| content.include?('marker') })
    assert_equal [copy, nil], config_of(adapter).values_at('base_model_name_or_path', 'revision')
    assert_equal copy, adapter.metadata['base_model']
    loaded = PyCall.import_module('peft').AutoPeftModelForCausalLM.from_pretrained(adapter.path)

    assert_equal copy, loaded.get_base_model.name_or_path.to_s
  end

  # The base model does not exist, so a refusal that names the config came before anything tried to load it.
  def test_refuses_what_rpeft_does_not_train_before_loading_the_base_model
    source = train(TINY_LLAMA)
    config = config_of(source)
    {'use_rslora' => true, 'bias' => 'all', 'modules_to_save' => ['lm_head'], 'init_lora_weights' => 'mica', 'rank_pattern' => {'q_proj' => 4},
     'alora_invocation_tokens' => [1], 'layer_replication' => [[0, 1]], 'task_type' => "\nAdapter saved\n", 'r' => true, 'lora_alpha' => 'x',
     'lora_dropout' => 1, 'use_dora' => true, 'trainable_token_indices' => {'a b' => [1]}, 'target_modules' => '.*q_proj'}.each do |field, value|
      message = refusal(source, config.merge(field => value), base_model: 'missing/base')

      assert_match(/the adapter's config sets #{field} to something RPEFT does not train with/, message, field)
      refute_includes message, 'Adapter saved'
    end
    ['q_proj`](x)', "q_proj\n# Heading", 'q.*'].each do |name|
      assert_match(/sets target_modules to something/, refusal(source, config.merge('target_modules' => [name]), base_model: 'missing/base'), name)
    end
    assert_match(/sets "some\\nfield", which the installed PEFT does not know; upgrade it/, refusal(source, config.merge("some\nfield" => 1), base_model: 'missing/base'))
    assert_match(/trained on a revision of its base model/, refusal(source, config.merge('revision' => 'abc123')))
  end

  def test_refuses_weights_its_config_does_not_describe
    source = train(TINY_LLAMA)
    edit = PyCall.eval('rpeft_test_edit_weights')
    name = 'base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight'
    edit.call(source.path, name, nil)
    assert_match(/not those its config describes: 1 missing, 0 unexpected/, refusal(source))

    source = train(TINY_LLAMA)
    edit.call(source.path, nil, 'base_model.model.model.norm.weight')
    assert_match(/0 missing, 1 unexpected/, refusal(source))

    File.delete(File.join(source.path, 'adapter_model.safetensors'))
    assert_match(/the adapter holds no weights/, refusal(source))
  end

  def test_the_rows_of_the_end_of_turn_go_on_training
    [false, true].each do |tied|
      model = base_style_qwen2(tied)
      source = train(model, dataset: MESSAGES)
      rows = config_of(source)['trainable_token_indices']
      assert_equal tied ? [IM_END] : {'model.embed_tokens' => [IM_END], 'lm_head' => [IM_END]}, rows

      adapter = further(source, dataset: MESSAGES, learning_rate: 1e-2)

      assert_equal rows, config_of(adapter)['trainable_token_indices']
      assert_operator PyCall.eval('rpeft_test_token_rows_moved').call(source.path, adapter.path), :>, 1e-4
      PyCall.eval('rpeft_test_edit_weights').call(source.path, 'trainable_tokens', nil)
      assert_match(/[12] missing, 0 unexpected/, refusal(source, dataset: MESSAGES))
    end
  end

  # As plain PEFT may name them: the input embeddings alone, whose rows it trains as one with those of a tied output layer.
  def test_rows_named_on_the_input_embeddings_cover_a_tied_output_layer
    source = train(base_style_qwen2(true), dataset: MESSAGES)
    rewrite_config(source, 'trainable_token_indices' => {'embed_tokens' => [IM_END]})
    adapter = further(source, dataset: MESSAGES, learning_rate: 1e-2)

    assert_operator PyCall.eval('rpeft_test_token_rows_moved').call(source.path, adapter.path), :>, 1e-4
    assert PyCall.eval('rpeft_test_output_follows_the_rows').call(adapter.path, IM_END)
  end

  def test_keeps_token_rows_the_new_examples_do_not_need
    source = train(base_style_qwen2(false), dataset: MESSAGES)
    # Without RPEFT's record of the format, an adapter goes on with any.
    File.delete(File.join(source.path, 'rpeft_metadata.json'))
    adapter = further(RPEFT::LoRA::Adapter.load(source.path))

    assert_equal config_of(source)['trainable_token_indices'], config_of(adapter)['trainable_token_indices']
  end

  def test_refuses_messages_an_adapter_cannot_learn_to_end
    model = base_style_qwen2(false)
    # As plain PEFT leaves it, with no record of the format.
    source = train(model)
    File.delete(File.join(source.path, 'rpeft_metadata.json'))
    source = RPEFT::LoRA::Adapter.load(source.path)
    [nil, {'model.embed_tokens' => [5], 'lm_head' => [5]}, {'embed_tokens' => [IM_END]}, [IM_END]].each do |rows|
      message = refusal(source, config_of(source).merge('trainable_token_indices' => rows), dataset: MESSAGES)

      assert_match(/never learned the token that ends a turn, and this adapter does not train it/, message, rows.inspect)
    end
  end

  private

  def output
    File.join(@workdir, "adapter-#{@trained = @trained.to_i + 1}")
  end

  # At a learning rate that takes the adapter well away from its base model.
  def train(model, dataset: TEXT * 5, **options)
    RPEFT::LoRA.train(model: model, dataset: dataset, output_dir: output, rank: 4, epochs: 3, learning_rate: 5e-2, **RUN, **options)
  end

  def further(adapter, dataset: TEXT, epochs: 1, **options)
    adapter.train(dataset: dataset, output_dir: output, epochs: epochs, **RUN, **options)
  end

  # The error of training an adapter further, whose config is replaced for it.
  def refusal(source, config = nil, dataset: TEXT, base_model: nil)
    file = File.join(source.path, 'adapter_config.json')
    original = File.read(file)
    File.write(file, JSON.generate(config)) if config
    assert_raises(RPEFT::TrainingError, config.inspect) {
      RPEFT::LoRA::Adapter.load(source.path, base_model: base_model).train(dataset: dataset, output_dir: output, epochs: 1, **RUN)
    }.message
  ensure
    File.write(file, original)
  end

  def config_of(adapter)
    JSON.parse(File.read(File.join(adapter.path, 'adapter_config.json')))
  end

  def rewrite_config(adapter, values)
    File.write(File.join(adapter.path, 'adapter_config.json'), JSON.generate(config_of(adapter).merge(values)))
  end

  def contents(adapter)
    Dir.children(adapter.path).sort.to_h { |name| [name, File.binread(File.join(adapter.path, name))] }
  end

  def logits(model, adapter = nil)
    PyCall.eval('rpeft_test_logits').call(model, adapter&.path)
  end

  def difference(left, right)
    PyCall.eval('rpeft_test_difference').call(left, right)
  end

  # A base model as shipped: it ends a text, and never learned to end a turn.
  def base_style_qwen2(tied)
    PyCall.eval('rpeft_test_base_style').call(TINY_QWEN2, File.join(@workdir, "qwen2-#{tied}"), tied).to_s
  end

  def define_python_helpers
    PyCall.exec(<<~PYTHON)
      import os
      import torch
      import transformers

      def rpeft_test_logits(model, adapter):
          """What a model answers to fixed inputs in evaluation mode, with the adapter applied by plain PEFT."""
          from peft import PeftModel
          loaded = transformers.AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32)
          if adapter is not None:
              loaded = PeftModel.from_pretrained(loaded, adapter)
          loaded.eval()
          with torch.no_grad():
              return loaded(input_ids=torch.tensor([[5, 17, 42, 9, 100, 3]])).logits

      def rpeft_test_difference(left, right):
          return float((left - right).abs().max())

      def rpeft_test_gpt2(path, tokenizer_source):
          tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_source)
          tokenizer.save_pretrained(path)
          torch.manual_seed(0)
          config = transformers.GPT2Config(vocab_size=len(tokenizer), n_embd=16, n_layer=2, n_head=2, bos_token_id=1, eos_token_id=2, pad_token_id=2)
          transformers.GPT2LMHeadModel(config).save_pretrained(path)
          return path

      def rpeft_test_copy(model, path):
          loaded = transformers.AutoModelForCausalLM.from_pretrained(model)
          loaded.generation_config = transformers.GenerationConfig(bos_token_id=0, eos_token_id=1)
          loaded.save_pretrained(path)
          transformers.AutoTokenizer.from_pretrained(model).save_pretrained(path)

      def rpeft_test_base_style(source, path, tied):
          tokenizer = transformers.AutoTokenizer.from_pretrained(source)
          tokenizer.eos_token = "<|endoftext|>"
          tokenizer.save_pretrained(path)
          model = transformers.AutoModelForCausalLM.from_pretrained(source, tie_word_embeddings=tied)
          model.generation_config.eos_token_id = tokenizer.eos_token_id
          if tied:
              model.get_output_embeddings().weight = model.get_input_embeddings().weight
          model.save_pretrained(path)
          return path

      def rpeft_test_edit_weights(adapter, remove, add):
          from safetensors.torch import load_file, save_file
          path = os.path.join(adapter, "adapter_model.safetensors")
          weights = load_file(path)
          if remove is not None:
              gone = [name for name in weights if remove in name]
              assert gone, sorted(weights)
              weights = {name: tensor for name, tensor in weights.items() if name not in gone}
          if add is not None:
              weights[add] = torch.zeros(16)
          save_file(weights, path, metadata={"format": "pt"})

      def rpeft_test_output_follows_the_rows(adapter, token):
          """Whether the output layer scores the token by its trained row, which is also the row it is embedded with."""
          from peft import AutoPeftModelForCausalLM
          model = AutoPeftModelForCausalLM.from_pretrained(adapter, dtype=torch.float32)
          model.eval()
          with torch.no_grad():
              row = model.get_input_embeddings()(torch.tensor([token]))[0]
              hidden = torch.ones(1, row.shape[0])
              return abs(float(model.get_output_embeddings()(hidden)[0, token] - row.sum())) < 1e-4

      def rpeft_test_token_rows_moved(before, after):
          from safetensors.torch import load_file
          a, b = (load_file(os.path.join(path, "adapter_model.safetensors")) for path in (before, after))
          rows = [name for name in a if "trainable_tokens" in name]
          assert rows and a.keys() == b.keys()
          return min(float((a[name] - b[name]).abs().max()) for name in rows)
    PYTHON
  end
end
