# frozen_string_literal: true

require 'test_helper'

# Trains a tiny model for real, on CPU, to see that a seed repeats a run; see test_lora_integration.rb for what the
# environment needs.
class TestSeedIntegration < Minitest::Test
  TINY_LLAMA = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
  EXAMPLES = Array.new(8) { |i| {text: "Ruby example number #{i} is a line of its own."} }.freeze

  def setup
    skip('set RPEFT_INTEGRATION=1 to run integration tests') unless ENV['RPEFT_INTEGRATION'] == '1'

    RPEFT.backend = nil
    RPEFT.check
    @workdir = Dir.mktmpdir('rpeft_integration')
    define_python_helpers
  end

  def teardown
    PyCall.exec('rpeft_test_seed_restore()') if @workdir
    RPEFT.backend = nil
    FileUtils.remove_entry(@workdir) if @workdir
  end

  def test_the_same_seed_gives_the_same_adapter
    [{}, {target_modules: 'all-linear'}, {dropout: 0.5}].each do |options|
      first = weights(train(**options, seed: 7))

      assert_equal first, weights(train(**options, seed: 7)), options.inspect
      refute_equal first, weights(train(**options, seed: 8)), options.inspect
    end
  end

  def test_lora_starts_from_the_same_weights_whatever_loading_drew
    first = weights(train(learning_rate: 1e-12))
    PyCall.exec('rpeft_test_seed_draws.append(3)')

    assert_equal first, weights(train(learning_rate: 1e-12))
  end

  def test_weights_the_base_model_lacks_are_drawn_from_the_seed_too
    base = File.join(@workdir, 'headless')
    PyCall.eval('rpeft_test_seed_headless').call(base, TINY_LLAMA)

    assert_equal weights(train(model: base, seed: 7)), weights(train(model: base, seed: 7))
  end

  def test_the_trainer_follows_the_seed_and_the_split_does_not
    [7, 8].each do |seed|
      train(eval_split: 0.25, seed: seed)
    end
    splits = JSON.parse(PyCall.eval('json.dumps(rpeft_test_seed_splits)'))

    assert_equal 2, splits.size
    assert_equal 2, splits.first.size
    assert_equal splits.first, splits.last
    # The Trainer orders the examples and draws dropout by it.
    assert_equal [7, 8], PyCall.eval('rpeft_test_seed_seeds').to_a
  end

  def test_a_run_resumes_with_the_seed_of_its_checkpoint_alone
    whole = train(epochs: 2, seed: 7, checkpoints: true)
    interrupt('resumed', epochs: 2, seed: 7)

    assert_refused(7, 8) do
      train(epochs: 2, seed: 8, checkpoints: true, resume: true, output: 'resumed')
    end
    assert_path_exists checkpoint('resumed')

    PyCall.exec('rpeft_test_seed_updates.clear()')
    resumed = train(epochs: 2, seed: 7, checkpoints: true, resume: true, output: 'resumed')

    # Four updates an epoch: the resumed run made those of the second alone.
    assert_equal 4, PyCall.eval('len(rpeft_test_seed_updates)')
    assert_equal weights(whole), weights(resumed)
  end

  # As RPEFT left it before a seed could be chosen, when every run had 42.
  def test_a_checkpoint_without_a_seed_was_trained_with_the_former_one
    interrupt('older', epochs: 3, seed: 42)
    state_file = File.join(checkpoint('older'), 'trainer_state.json')
    state = JSON.parse(File.read(state_file))

    refute_nil state['stateful_callbacks'].delete('TrainingSeed')
    File.write(state_file, JSON.generate(state))

    assert_refused(42, 7) do
      train(epochs: 3, seed: 7, checkpoints: true, resume: true, output: 'older')
    end
    interrupt('older', after: 2, epochs: 3, seed: 42, resume: true)

    assert_path_exists checkpoint('older', 8)
    PyCall.exec('rpeft_test_seed_updates.clear()')
    train(epochs: 3, seed: 42, checkpoints: true, resume: true, output: 'older')

    assert_equal 4, PyCall.eval('len(rpeft_test_seed_updates)')
  end

  def test_a_later_run_that_left_no_checkpoint_does_not_speak_for_an_earlier_one
    interrupt('shared', epochs: 2, seed: 7)
    assert_raises(ArgumentError) do
      train(epochs: 2, seed: 42, checkpoints: true, output: 'shared', logging: 1) { raise ArgumentError, 'stop' }
    end

    assert_refused(7, 42) do
      train(epochs: 2, seed: 42, checkpoints: true, resume: true, output: 'shared')
    end
    train(epochs: 2, seed: 7, checkpoints: true, resume: true, output: 'shared')
  end

  private

  # The generators are left in another state before every run, as other code in the process would.
  def train(model: TINY_LLAMA, output: nil, logging: 5, **options, &block)
    @trained = @trained.to_i + 1
    PyCall.exec("rpeft_test_seed_unsettle(#{@trained}, #{logging})")
    RPEFT::LoRA.train(
      model: model, dataset: EXAMPLES, output_dir: File.join(@workdir, output || "adapter-#{@trained}"),
      rank: 2, epochs: 1, batch_size: 2, max_length: 64, device: :cpu, **options, &block
    )
  end

  # Ends a run with the given epoch, whose checkpoint is still saved.
  def interrupt(output, after: 1, **options)
    assert_raises(ArgumentError) do
      train(**options, checkpoints: true, output: output, logging: 1) { |progress| raise ArgumentError, 'stop' if progress.epoch >= after }
    end
    assert_path_exists checkpoint(output, after * 4)
  end

  def checkpoint(output, step = 4)
    File.join(@workdir, output, '.trainer', "checkpoint-#{step}")
  end

  def assert_refused(trained, given, &block)
    PyCall.exec('rpeft_test_seed_updates.clear()')
    error = assert_raises(RPEFT::TrainingError, &block)

    assert_match(/trained with seed: #{trained}, not #{given}; resume with the same seed:/, error.message)
    assert_equal 0, PyCall.eval('len(rpeft_test_seed_updates)')
  end

  # The bytes of the file, which holds the tensors in a fixed order, so equal bytes are equal weights to the bit.
  def weights(adapter)
    File.binread(File.join(adapter.path, 'adapter_model.safetensors')).hash
  end

  def define_python_helpers
    PyCall.exec(<<~PYTHON)
      import json
      import random
      import accelerate
      import numpy
      import torch
      import transformers
      from rpeft_backend import _data, _models, _training

      rpeft_test_seed_draws = []
      rpeft_test_seed_splits = []
      rpeft_test_seed_updates = []
      rpeft_test_seed_logging = [5]
      rpeft_test_seed_seeds = []
      rpeft_test_seed_originals = (_models.load_tokenizer_and_model, _data.hold_out, accelerate.Accelerator.clip_grad_norm_, transformers.TrainingArguments)

      def rpeft_test_seed_load(*args, **kwargs):
          loaded = rpeft_test_seed_originals[0](*args, **kwargs)
          for count in rpeft_test_seed_draws:
              torch.rand(count)
          return loaded

      def rpeft_test_seed_hold_out(*args, **kwargs):
          trained, held = rpeft_test_seed_originals[1](*args, **kwargs)
          rpeft_test_seed_splits.append([list(ids) for ids in held["input_ids"]])
          return trained, held

      # Accelerate clips once an update, in every version RPEFT supports.
      def rpeft_test_seed_clip(self, *args, **kwargs):
          rpeft_test_seed_updates.append(1)
          return rpeft_test_seed_originals[2](self, *args, **kwargs)

      def rpeft_test_seed_arguments(*args, **kwargs):
          rpeft_test_seed_seeds.append(kwargs["seed"])
          return rpeft_test_seed_originals[3](*args, **dict(kwargs, logging_steps=rpeft_test_seed_logging[0]))

      rpeft_test_seed_arguments.__dataclass_fields__ = transformers.TrainingArguments.__dataclass_fields__
      _models.load_tokenizer_and_model = rpeft_test_seed_load
      _data.hold_out = rpeft_test_seed_hold_out
      accelerate.Accelerator.clip_grad_norm_ = rpeft_test_seed_clip
      transformers.TrainingArguments = rpeft_test_seed_arguments

      def rpeft_test_seed_restore():
          _models.load_tokenizer_and_model, _data.hold_out, accelerate.Accelerator.clip_grad_norm_, transformers.TrainingArguments = rpeft_test_seed_originals

      def rpeft_test_seed_unsettle(number, logging):
          rpeft_test_seed_logging[0] = logging
          random.seed(1000 + number)
          numpy.random.seed(1000 + number)
          torch.manual_seed(1000 + number)

      def rpeft_test_seed_headless(path, tokenizer_source):
          tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_source)
          tokenizer.save_pretrained(path)
          config = transformers.LlamaConfig(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                                            num_key_value_heads=2, tie_word_embeddings=False, bos_token_id=1, eos_token_id=2, pad_token_id=2)
          transformers.LlamaModel(config).save_pretrained(path)
    PYTHON
  end
end
