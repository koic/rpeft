# frozen_string_literal: true

require 'test_helper'

# Trains tiny models for real, on CPU, with gradient accumulation and checkpointing; see test_lora_integration.rb for
# what the environment needs.
class TestLessMemoryIntegration < Minitest::Test
  include FourBitModel

  TINY_LLAMA = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
  # It pads on the right; a batch padded on the left trains on a token more per shorter example, as the README says.
  TINY_QWEN2 = 'trl-internal-testing/tiny-Qwen2ForCausalLM-2.5'
  TEXT = [{text: 'Ruby is a language for programmer happiness.'}].freeze
  # Answers of unequal length behind masked prompts, so that the targets differ in number whatever the padding.
  INSTRUCTIONS = [
    {instruction: 'Say one word.', output: 'Ruby'},
    {instruction: 'Say more.', output: 'Ruby is a dynamic language'},
    {instruction: 'Say a sentence.', output: 'Ruby was made by Matz in Japan in the nineties.'},
    {instruction: 'Say it all.', output: 'Ruby is dynamic, open source, and focused on simplicity and on the happiness of those who write it.'}
  ].freeze

  def setup
    skip('set RPEFT_INTEGRATION=1 to run integration tests') unless ENV['RPEFT_INTEGRATION'] == '1'

    RPEFT.backend = nil
    RPEFT.check
    @workdir = Dir.mktmpdir('rpeft_integration')
    define_python_helpers
  end

  def teardown
    PyCall.exec('rpeft_test_restore()') if @workdir
    RPEFT.backend = nil
    FileUtils.remove_entry(@workdir) if @workdir
  end

  def test_accumulated_gradients_weigh_tokens_as_one_larger_batch_does
    together = gradients(model: TINY_QWEN2, dataset: INSTRUCTIONS, batch_size: 4, gradient_accumulation_steps: 1).first
    accumulated = gradients(model: TINY_QWEN2, dataset: INSTRUCTIONS, batch_size: 1, gradient_accumulation_steps: 4).first

    assert_same_gradients together, accumulated
  end

  def test_a_model_that_ignores_the_count_has_its_batches_averaged_by_the_trainer
    # PEFT refuses LoRA on some of Mamba's linear layers, so its targets are named.
    kinds = {'mamba' => %w(in_proj x_proj), 'xglm' => 'all-linear', 'bart' => 'all-linear'}
    kinds.each do |kind, targets|
      model = tiny(kind)
      together = gradients(model: model, dataset: TEXT * 4, batch_size: 4, gradient_accumulation_steps: 1, target_modules: targets).first
      accumulated = gradients(model: model, dataset: TEXT * 4, batch_size: 1, gradient_accumulation_steps: 4, target_modules: targets).first

      assert_same_gradients together, accumulated, kind
      # Whether the Trainer is told to divide follows the model's source, which for Mamba and XGLM differs between versions of Transformers.
      passes = PyCall.import_module('rpeft_backend._accumulation').passes_num_items(PyCall.eval('type(rpeft_test_trainers[-1].model.get_base_model())'))
      assert_equal passes, PyCall.eval('rpeft_test_trainers[-1].model_accepts_loss_kwargs'), kind
      refute passes, kind if kind == 'bart'
    end
    gradients(batch_size: 1, gradient_accumulation_steps: 4)

    assert PyCall.eval('rpeft_test_trainers[-1].model_accepts_loss_kwargs'), 'a Llama keeps the Trainer counting tokens'
  end

  def test_a_last_partial_group_is_a_mean_like_the_others
    # Five identical examples, and steps too small to change the weights, so that every batch gives the same gradient.
    [[TINY_LLAMA, nil], [tiny('mamba'), %w(in_proj x_proj)]].each do |model, targets|
      full, partial = gradients(model: model, dataset: TEXT * 5, batch_size: 1, gradient_accumulation_steps: 4, learning_rate: 1e-12, target_modules: targets)

      assert_same_gradients full, partial, model
    end
  end

  def test_accumulation_counts_updates_as_steps
    totals = {}
    [[4, 2, 2], [5, 4, 1]].each do |examples, accumulation, epochs|
      seen = []
      train(dataset: TEXT * examples, eval_dataset: TEXT, batch_size: 1, gradient_accumulation_steps: accumulation, epochs: epochs) do |progress|
        seen << progress.total_steps
      end
      totals[[examples, accumulation]] = seen.uniq
    end

    assert_equal({[4, 2] => [4], [5, 4] => [2]}, totals)
  end

  def test_a_model_given_a_loss_term_of_its_own_keeps_it_as_transformers_accumulates_it
    model = tiny('bamba')
    together = gradients(model: model, dataset: TEXT * 4, batch_size: 4, gradient_accumulation_steps: 1, target_modules: 'all-linear').first
    accumulated = gradients(model: model, dataset: TEXT * 4, batch_size: 1, gradient_accumulation_steps: 4, target_modules: 'all-linear').first
    without = gradients(model: tiny('bamba', z_loss: 0.0), dataset: TEXT * 4, batch_size: 4, gradient_accumulation_steps: 1, target_modules: 'all-linear').first

    assert PyCall.eval('rpeft_test_trainers[-1].model_accepts_loss_kwargs')
    # The z-loss is still in the loss, and counts once per batch of the group: four times its share in one batch of four.
    z_loss = together.zip(without).map { |a, b| a - b }
    assert_operator z_loss.map(&:abs).max, :>, 1e-6
    assert_same_gradients without.zip(z_loss).map { |a, b| a + (4 * b) }, accumulated
  end

  def test_checkpointing_recomputes_in_training_alone_and_learns_the_same
    plain = train(dataset: INSTRUCTIONS, eval_dataset: INSTRUCTIONS, batch_size: 4, dropout: 0.0, output: 'plain')
    PyCall.exec('rpeft_test_checkpoints.clear()')
    checkpointed = train(dataset: INSTRUCTIONS, eval_dataset: INSTRUCTIONS, batch_size: 4, dropout: 0.0, gradient_checkpointing: true, output: 'checkpointed')
    calls = PyCall.eval('rpeft_test_checkpoints').to_a.map(&:to_a)

    assert_operator calls.count { |training, _| training }, :>, 0
    assert(calls.none? { |training, _| !training }, 'evaluation recomputes nothing')
    assert(calls.all? { |_, reentrant| reentrant == false })
    assert_equal [true, 4], training(checkpointed, 'gradient_checkpointing', 'eval_batch_size')
    assert_equal [false, 8], training(plain, 'gradient_checkpointing', 'eval_batch_size')
    assert_operator PyCall.eval('rpeft_test_weight_difference').call(plain.path, checkpointed.path), :<, 1e-4
    assert_instance_of String, checkpointed.generate('Ruby is', max_new_tokens: 4, device: :cpu)
  end

  def test_false_turns_off_checkpointing_a_config_turned_on
    model = tiny('llama', checkpointing: true)
    states = [nil, true, false].map { |value| training(train(model: model, gradient_checkpointing: value, output: "gc-#{value.inspect}"), 'gradient_checkpointing') }

    assert_equal [true, true, false], states
  end

  def test_a_model_loaded_in_4_bit_checkpoints_unless_told_not_to
    skip('install bitsandbytes to run the quantization tests') unless PyCall.import_module('importlib.util').find_spec('bitsandbytes')

    model = wide_enough_for_4_bit(TINY_LLAMA)
    states = [nil, true, false].map { |value|
      adapter = train(model: model, quantization: :nf4, eval_dataset: TEXT, batch_size: 1, gradient_checkpointing: value, output: "nf4-#{value.inspect}")
      training(adapter, 'quantization', 'gradient_checkpointing', 'eval_batch_size')
    }

    assert_equal [['nf4', true, 8], ['nf4', true, 1], ['nf4', false, 8]], states
  end

  def test_evaluation_keeps_its_batch_of_8_unless_memory_is_to_be_saved
    data = INSTRUCTIONS * 3
    [[{batch_size: 1}, 8], [{batch_size: 4}, 8], [{batch_size: 1, gradient_accumulation_steps: 2}, 1], [{batch_size: 2, gradient_checkpointing: true}, 2],
     [{batch_size: 16, gradient_accumulation_steps: 2}, 8]].each do |options, expected|
      PyCall.exec('rpeft_test_eval_batches.clear()')
      train(dataset: data, eval_dataset: data, output: "eval-#{options.to_a.flatten.join('-')}", **options)

      assert_equal expected, PyCall.eval('max(rpeft_test_eval_batches)'), options.inspect
    end
  end

  def test_everything_together_and_resuming
    adapter = train(
      dataset: INSTRUCTIONS * 3, eval_split: 0.25, early_stopping_patience: 1, target_modules: 'all-linear', epochs: 3,
      batch_size: 1, gradient_accumulation_steps: 2, gradient_checkpointing: true
    )

    assert_equal [2, true, 1], training(adapter, 'gradient_accumulation_steps', 'gradient_checkpointing', 'eval_batch_size')

    options = {dataset: INSTRUCTIONS, eval_dataset: INSTRUCTIONS, batch_size: 1, gradient_accumulation_steps: 2, gradient_checkpointing: true, dropout: 0.0, epochs: 2, checkpoints: true}
    whole = train(**options, output: 'whole')
    assert_raises(ArgumentError) do
      train(**options, output: 'resumed') { |progress| raise ArgumentError, 'stop' if progress.eval_loss }
    end
    PyCall.exec('rpeft_test_gradients.clear()')
    resumed = train(**options, output: 'resumed', resume: true)

    # Two updates an epoch: the resumed run made the two of the second epoch alone.
    assert_equal [2, 4], [PyCall.eval('len(rpeft_test_gradients)'), PyCall.eval('rpeft_test_trainers[-1].state.global_step')]
    assert_operator PyCall.eval('rpeft_test_weight_difference').call(whole.path, resumed.path), :<, 1e-4
  end

  # Transformers 5.23 renamed gradient checkpointing, and warns of the names it had, which go in version 6.
  def test_no_name_transformers_is_about_to_remove_is_used
    model = tiny('llama', checkpointing: true)
    PyCall.exec(<<~PYTHON)
      import warnings
      rpeft_test_filters = warnings.filters[:]
      warnings.filterwarnings("error", message=".*gradient_checkpointing", category=FutureWarning)
    PYTHON

    states = [nil, true, false].map { |value| training(train(model: model, gradient_checkpointing: value), 'gradient_checkpointing') }

    assert_equal [true, true, false], states
  ensure
    PyCall.exec('warnings.filters[:] = rpeft_test_filters')
  end

  def test_a_model_that_cannot_checkpoint_fails_the_run
    PyCall.exec('rpeft_test_unsupported = transformers.LlamaForCausalLM.supports_gradient_checkpointing; transformers.LlamaForCausalLM.supports_gradient_checkpointing = False')
    error = assert_raises(RPEFT::TrainingError) { train(gradient_checkpointing: true, output: 'unsupported') }

    assert_match(/LlamaForCausalLM does not support (gradient|activation) checkpointing/, error.message)
    refute_path_exists File.join(@workdir, 'unsupported', 'adapter_model.safetensors')
  ensure
    PyCall.exec('transformers.LlamaForCausalLM.supports_gradient_checkpointing = rpeft_test_unsupported')
  end

  def test_the_count_reaches_the_loss_function_as_the_source_reads
    accumulation = PyCall.import_module('rpeft_backend._accumulation')
    {
      "def forward(self, x, **kwargs):\n    return self.loss_function(x, **kwargs)\n" => true,
      "def forward(self, x, num_items_in_batch=None):\n    return self.loss_function(x, num_items_in_batch=num_items_in_batch)\n" => true,
      "def forward(self, x, **kwargs):\n    return self.loss_function(x)\n" => false,
      "def forward(self, x, **kwargs):\n    other = {}\n    return self.loss_function(x, **other)\n" => false,
      "def forward(self, x, **kwargs):\n    return loss_function(x, **kwargs)\n" => false,
      "x = 1\n" => false
    }.each do |source, expected|
      assert_equal expected, accumulation.reaches_loss_function(source), source
    end
    transformers = PyCall.import_module('transformers')
    {'LlamaForCausalLM' => true, 'Qwen2ForCausalLM' => true, 'BambaForCausalLM' => true, 'BartForCausalLM' => false}.each do |name, expected|
      assert_equal expected, accumulation.passes_num_items(PyCall.getattr(transformers, name)), name
    end
  end

  private

  # A run without an output of its own gets a directory of its own; one with an output reuses it, as resume: true needs.
  def train(model: TINY_LLAMA, dataset: TEXT * 4, output: nil, **options, &block)
    options = {rank: 2, epochs: 1, batch_size: 2, max_length: 64, device: :cpu}.merge(options)
    # LoRA's weights are drawn before the Trainer seeds its run, so runs to compare start from the same numbers.
    PyCall.exec('torch.manual_seed(0)')
    RPEFT::LoRA.train(model: model, dataset: dataset, output_dir: File.join(@workdir, output || "adapter-#{@trained = @trained.to_i + 1}"), **options, &block)
  end

  def training(adapter, *keys)
    values = adapter.metadata['training'].values_at(*keys)
    keys.one? ? values.first : values
  end

  # The gradients of each update, taken before they are clipped, flattened in a fixed order.
  def gradients(**options)
    PyCall.exec('rpeft_test_gradients.clear()')
    train(dropout: 0.0, **options)
    JSON.parse(PyCall.eval('json.dumps(rpeft_test_gradients)'))
  end

  def assert_same_gradients(expected, actual, message = nil)
    assert_equal expected.size, actual.size, message
    scale = expected.map(&:abs).max
    worst = expected.zip(actual).map { |a, b| (a - b).abs }.max

    assert_operator worst, :<=, 1e-4 * scale, "#{message}: gradients differ by #{worst} against #{scale}"
  end

  # A tiny model of an architecture, saved with the tiny Llama's tokenizer.
  def tiny(kind, checkpointing: false, z_loss: 0.1)
    path = File.join(@workdir, "tiny-#{kind}-#{checkpointing}-#{z_loss}")
    PyCall.eval('rpeft_test_tiny').call(kind, path, TINY_LLAMA, checkpointing, z_loss)
    path
  end

  def define_python_helpers
    PyCall.exec(<<~PYTHON)
      import json
      import torch
      import transformers
      import transformers.modeling_utils
      import accelerate

      rpeft_test_gradients = []
      rpeft_test_checkpoints = []
      rpeft_test_eval_batches = []
      rpeft_test_trainers = []
      rpeft_test_originals = {
          "clip": accelerate.Accelerator.clip_grad_norm_,
          "checkpoint": transformers.modeling_utils.checkpoint,
          "prediction_step": transformers.Trainer.prediction_step,
          "init": transformers.Trainer.__init__,
      }

      # Accelerate clips for the Trainer in every version RPEFT supports, so the gradients are taken there.
      def rpeft_test_clip(self, parameters, *args, **kwargs):
          parameters = list(parameters)
          rpeft_test_gradients.append([float(value) for p in parameters if p.grad is not None for value in p.grad.flatten()])
          return rpeft_test_originals["clip"](self, parameters, *args, **kwargs)

      def rpeft_test_checkpoint(function, *args, use_reentrant=None, **kwargs):
          rpeft_test_checkpoints.append((torch.is_grad_enabled(), use_reentrant))
          return rpeft_test_originals["checkpoint"](function, *args, use_reentrant=use_reentrant, **kwargs)

      def rpeft_test_prediction_step(self, model, inputs, *args, **kwargs):
          rpeft_test_eval_batches.append(int(inputs["input_ids"].shape[0]))
          return rpeft_test_originals["prediction_step"](self, model, inputs, *args, **kwargs)

      def rpeft_test_init(self, *args, **kwargs):
          rpeft_test_originals["init"](self, *args, **kwargs)
          rpeft_test_trainers.append(self)

      accelerate.Accelerator.clip_grad_norm_ = rpeft_test_clip
      transformers.modeling_utils.checkpoint = rpeft_test_checkpoint
      transformers.Trainer.prediction_step = rpeft_test_prediction_step
      transformers.Trainer.__init__ = rpeft_test_init

      def rpeft_test_restore():
          accelerate.Accelerator.clip_grad_norm_ = rpeft_test_originals["clip"]
          transformers.modeling_utils.checkpoint = rpeft_test_originals["checkpoint"]
          transformers.Trainer.prediction_step = rpeft_test_originals["prediction_step"]
          transformers.Trainer.__init__ = rpeft_test_originals["init"]
          rpeft_test_trainers.clear()

      def rpeft_test_tiny(kind, path, tokenizer_source, checkpointing, z_loss):
          torch.manual_seed(0)
          tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_source)
          tokenizer.save_pretrained(path)
          vocab = len(tokenizer)
          special = dict(bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
          if kind == "llama":
              config = transformers.LlamaConfig(vocab_size=vocab, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, **special)
          elif kind == "mamba":
              config = transformers.MambaConfig(vocab_size=vocab, hidden_size=16, num_hidden_layers=2, state_size=4, **special)
          elif kind == "xglm":
              config = transformers.XGLMConfig(vocab_size=vocab, d_model=16, ffn_dim=32, num_layers=2, attention_heads=2, dropout=0.0, attention_dropout=0.0, activation_dropout=0.0, **special)
          elif kind == "bart":
              config = transformers.BartConfig(vocab_size=vocab, d_model=16, encoder_ffn_dim=32, decoder_ffn_dim=32, encoder_layers=1, decoder_layers=2, encoder_attention_heads=2,
                                               decoder_attention_heads=2, dropout=0.0, attention_dropout=0.0, activation_dropout=0.0, is_decoder=True, is_encoder_decoder=False, **special)
              model = transformers.BartForCausalLM(config)
          elif kind == "bamba":
              config = transformers.BambaConfig(vocab_size=vocab, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                                                mamba_n_heads=2, mamba_d_head=16, mamba_d_state=4, attn_layer_indices=[1], z_loss_coefficient=z_loss, **special)
          if kind != "bart":
              model = transformers.AutoModelForCausalLM.from_config(config)
          if checkpointing:
              model.config.gradient_checkpointing = True
          model.save_pretrained(path)

      def rpeft_test_weight_difference(left, right):
          """The largest difference between the adapters' weights, relative to the largest weight; 1.0 for different keys."""
          from safetensors.torch import load_file
          a, b = load_file(left + "/adapter_model.safetensors"), load_file(right + "/adapter_model.safetensors")
          if a.keys() != b.keys():
              return 1.0
          scale = max(float(t.abs().max()) for t in a.values())
          return max(float((a[name] - b[name]).abs().max()) for name in a) / scale
    PYTHON
  end
end
