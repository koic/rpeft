# frozen_string_literal: true

require 'test_helper'

# Trains a tiny model for real, on CPU, with the validation losses the test gives, so that which epoch is the best is
# certain; see test_lora_integration.rb for what the environment needs.
class TestEarlyStoppingIntegration < Minitest::Test
  include FourBitModel

  TINY_QWEN2 = 'trl-internal-testing/tiny-Qwen2ForCausalLM-2.5'
  ENDOFTEXT = 151_643
  CHAT = [
    {messages: [{role: 'user', content: 'What is Ruby?'}, {role: 'assistant', content: 'A language.'}]},
    {messages: [{role: 'user', content: 'Who made Ruby?'}, {role: 'assistant', content: 'Matz.'}]}
  ].freeze

  def setup
    skip('set RPEFT_INTEGRATION=1 to run integration tests') unless ENV['RPEFT_INTEGRATION'] == '1'

    RPEFT.backend = nil
    RPEFT.check
    @workdir = Dir.mktmpdir('rpeft_integration')
    @output = File.join(@workdir, 'adapter')
    control_losses
  end

  def teardown
    if @workdir
      PyCall.exec('transformers.Trainer.evaluation_loop = rpeft_test_evaluation_loop')
      FileUtils.remove_entry(@workdir)
    end
    RPEFT.backend = nil
  end

  def test_stops_once_the_loss_no_longer_falls_and_keeps_the_best_epoch
    adapter = train([5.0, 4.0, 4.5, 4.2], patience: 2, epochs: 10)

    assert_equal [2, 4, true, 2], training(adapter, 'best_epoch', 'completed_epochs', 'stopped_early', 'early_stopping_patience')
    assert_saved_weights_are_those_of_epoch(2, adapter)
    refute saved_weights_equal_those_of_epoch?(4, adapter)
    assert_equal([5.0, 4.0, 4.5, 4.2], training(adapter, 'history').first.filter_map { |entry| entry['eval_loss'] })
  end

  def test_an_improvement_starts_the_count_again
    adapter = train([5.0, 4.0, 4.5, 3.0, 3.5, 2.0], patience: 2, epochs: 6)

    assert_equal [6, 6, false], training(adapter, 'best_epoch', 'completed_epochs', 'stopped_early')
    assert_saved_weights_are_those_of_epoch(6, adapter)
  end

  def test_an_equal_loss_is_no_improvement
    adapter = train([4.0, 4.0], patience: 1, epochs: 3)

    assert_equal [1, 2, true], training(adapter, 'best_epoch', 'completed_epochs', 'stopped_early')
    assert_saved_weights_are_those_of_epoch(1, adapter)
  end

  def test_patience_that_runs_out_at_the_last_epoch_or_never_cuts_nothing_short
    [2, 5].each do |patience|
      adapter = train([4.0, 4.5, 5.0], patience: patience, epochs: 3, output: "patience-#{patience}")

      assert_equal [1, 3, false], training(adapter, 'best_epoch', 'completed_epochs', 'stopped_early')
      assert_saved_weights_are_those_of_epoch(1, adapter)
    end
  end

  def test_the_best_epoch_comes_back_with_the_token_rows_trained_for_the_end_of_turn
    [false, true].each do |tied|
      adapter = train([4.0, 4.5], patience: 1, epochs: 3, model: base_style_qwen2(tied: tied), output: "tied-#{tied}")

      assert_path_exists File.join(adapter.path, 'adapter_config.json')
      refute_nil JSON.parse(File.read(File.join(adapter.path, 'adapter_config.json')))['trainable_token_indices']
      # The rows of the input embeddings, and those of the output layer where it has weights of its own.
      assert_equal(tied ? 1 : 2, weights(adapter).keys.count { |name| name.include?('token_adapter') })
      assert_saved_weights_are_those_of_epoch(1, adapter)
      refute saved_weights_equal_those_of_epoch?(2, adapter)
    end
  end

  def test_the_best_epoch_comes_back_on_a_model_loaded_in_4_bit
    skip('install bitsandbytes to run the quantization tests') unless PyCall.import_module('importlib.util').find_spec('bitsandbytes')

    adapter = train([4.0, 4.5], patience: 1, epochs: 3, model: wide_enough_for_4_bit(base_style_qwen2), quantization: :nf4)

    assert_equal ['nf4', 1, 2, true], training(adapter, 'quantization', 'best_epoch', 'completed_epochs', 'stopped_early')
    assert_saved_weights_are_those_of_epoch(1, adapter)
    assert_equal ['cpu'], PyCall.eval('rpeft_test_devices').to_a.uniq
  end

  def test_the_validation_loss_recorded_is_the_saved_adapters
    adapter = train([4.0, 4.5], patience: 1, epochs: 3)
    # The weights the final evaluation ran on, which is the third after those of two epochs.
    assert saved_weights_equal_those_of_epoch?(3, adapter)
    assert_in_delta PyCall.eval('rpeft_test_measured[2]'), training(adapter, 'eval_loss').first
    assert_equal(2, training(adapter, 'history').first.count { |entry| entry['eval_loss'] })
  end

  def test_a_loss_that_is_not_finite_fails_the_run_and_saves_nothing
    {
      [Float::NAN] => 'at epoch 1', [4.0, Float::NAN] => 'at epoch 2', [4.0, Float::INFINITY] => 'at epoch 2',
      [-Float::INFINITY] => 'at epoch 1', [4.0, 4.5, Float::NAN] => 'for the adapter of the best epoch'
    }.each.with_index do |(losses, place), index|
      output = "diverged-#{index}"
      error = assert_raises(RPEFT::TrainingError) { train(losses, patience: 1, epochs: 3, output: output) }

      assert_match(/the validation loss became -?(nan|inf) #{place}/, error.message)
      refute_path_exists File.join(@workdir, output, 'adapter_model.safetensors')
    end
  end

  def test_weights_that_cannot_be_restored_fail_the_run_and_save_nothing
    {
      'weights.pop(next(name for name in weights if "lora_A" in name))' => /missing: \S*lora_A/,
      'weights["base_model.model.unknown.lora_A.weight"] = next(iter(weights.values()))' => /unexpected: \S*unknown/
    }.each.with_index do |(damage, message), index|
      output = "damaged-#{index}"
      PyCall.exec(<<~PYTHON)
        from rpeft_backend import _early_stopping
        rpeft_test_copy = _early_stopping._copy_weights
        def rpeft_test_damaged(model):
            weights = rpeft_test_copy(model)
            #{damage}
            return weights
        _early_stopping._copy_weights = rpeft_test_damaged
      PYTHON
      error = assert_raises(RPEFT::TrainingError) { train([4.0, 4.5], patience: 1, epochs: 3, output: output) }

      assert_match(message, error.message)
      refute_path_exists File.join(@workdir, output, 'adapter_model.safetensors')
    ensure
      PyCall.exec('_early_stopping._copy_weights = rpeft_test_copy')
    end
  end

  def test_an_exception_in_the_progress_block_still_ends_the_run_with_nothing_saved
    error = assert_raises(ArgumentError) {
      train([4.0, 4.5], patience: 1, epochs: 3) { |progress| raise ArgumentError, 'from the block' if progress.eval_loss&.>(4.2) }
    }

    assert_equal 'from the block', error.message
    refute_path_exists File.join(@output, 'adapter_model.safetensors')
  end

  def test_without_a_patience_the_last_epoch_is_kept
    adapter = train([4.0, 4.5], patience: nil, epochs: 2)

    assert_equal [nil, 2, nil, nil], training(adapter, 'best_epoch', 'completed_epochs', 'stopped_early', 'early_stopping_patience')
    assert_saved_weights_are_those_of_epoch(2, adapter)
    refute saved_weights_equal_those_of_epoch?(1, adapter)
  end

  def test_eval_split_holds_out_the_same_examples_every_time_and_trains_on_the_others
    records = Array.new(10) { |number| {text: "Ruby number #{number}"} }
    texts = records.map { |record| record[:text] }
    splits = Array.new(2) { |run|
      record_datasets
      adapter = train([4.0, 4.5], patience: 1, epochs: 3, dataset: records, eval_dataset: nil, eval_split: 0.25, output: "split-#{run}")

      # Datasets rounds the share held out up.
      assert_equal [0.25, 3, 1, true], training(adapter, 'eval_split', 'eval_examples', 'best_epoch', 'stopped_early')
      JSON.parse(PyCall.eval('json.dumps(rpeft_test_datasets)'))
    }
    trained, held = splits.first

    assert_equal splits.first, splits.last
    assert_equal [7, 3], [trained.size, held.size]
    assert_equal texts, (trained + held).sort
    refute_equal texts.last(3), held, 'the examples held out are not merely the last ones'
  ensure
    PyCall.exec('transformers.Trainer.__init__ = rpeft_test_init')
  end

  def test_a_resumed_run_holds_out_the_examples_the_first_one_did
    records = Array.new(10) { |number| {text: "Ruby number #{number}"} }
    record_datasets
    options = {patience: nil, epochs: 3, dataset: records, eval_dataset: nil, eval_split: 0.25, checkpoints: true}
    assert_raises(ArgumentError) do
      train([4.0, 4.5, 5.0], **options) { |progress| raise ArgumentError, 'stop' if progress.eval_loss&.>(4.2) }
    end
    first = JSON.parse(PyCall.eval('json.dumps(rpeft_test_datasets)'))
    PyCall.exec('rpeft_test_datasets.clear()')
    train([], **options, resume: true)

    assert_equal first, JSON.parse(PyCall.eval('json.dumps(rpeft_test_datasets)'))
  ensure
    PyCall.exec('transformers.Trainer.__init__ = rpeft_test_init')
  end

  def test_eval_split_refuses_to_leave_nothing_to_train_on
    # The second record of the last dataset has no answer, so it is skipped and leaves a single example to split.
    skipped = {messages: [{role: 'assistant', content: 'A greeting alone.'}]}
    {[CHAT.first] => [0.5, 1, 1], ([CHAT.first] * 3) => [0.9, 3, 3], [CHAT.first, skipped] => [0.5, 1, 1]}.each do |dataset, (share, held, examples)|
      error = assert_raises(RPEFT::DatasetError) { train([], patience: nil, epochs: 1, dataset: dataset, eval_dataset: nil, eval_split: share) }

      assert_match(/eval_split #{share} holds out #{held} of #{examples} examples, which leaves none to train on/, error.message)
    end
    train([], patience: nil, epochs: 1, dataset: CHAT, eval_dataset: nil, eval_split: 0.5)
  end

  def test_eval_split_warns_of_examples_on_both_sides
    _out, err = capture_subprocess_io {
      train([], patience: nil, epochs: 1, dataset: [CHAT.first] * 4, eval_dataset: nil, eval_split: 0.5)
    }

    assert_includes err, 'rpeft: 2 of the 2 examples held out also occur among those trained on'
  end

  def test_check_dataset_tells_a_model_it_cannot_load_from_a_bad_dataset
    assert_raises(RPEFT::ModelLoadError) do
      RPEFT::LoRA.check_dataset(model: File.join(@workdir, 'missing'), dataset: CHAT)
    end
  end

  private

  def train(losses, patience:, epochs:, model: TINY_QWEN2, output: 'adapter', dataset: CHAT, eval_dataset: CHAT, **options, &block)
    python_losses = losses.map { |loss| "float('#{loss.to_s.sub('Infinity', 'inf')}')" }.join(', ')
    PyCall.exec("rpeft_test_losses[:] = [#{python_losses}]; rpeft_test_weights.clear(); rpeft_test_measured.clear(); rpeft_test_devices.clear()")
    RPEFT::LoRA.train(
      model: model, dataset: dataset, eval_dataset: eval_dataset, output_dir: File.join(@workdir, output), rank: 2, epochs: epochs, batch_size: 2,
      learning_rate: 0.05, max_length: 64, device: :cpu, early_stopping_patience: patience, **options, &block
    )
  end

  # Gives each evaluation the next of the losses, until they run out, before the Trainer logs it or calls anything
  # with it, and keeps the weights it ran on.
  def control_losses
    PyCall.exec(<<~PYTHON)
      import transformers
      from peft import get_peft_model_state_dict
      rpeft_test_losses = []
      rpeft_test_weights = []
      rpeft_test_measured = []
      rpeft_test_devices = []
      rpeft_test_evaluation_loop = transformers.Trainer.evaluation_loop
      def rpeft_test_controlled_loop(self, *args, **kwargs):
          output = rpeft_test_evaluation_loop(self, *args, **kwargs)
          rpeft_test_measured.append(float(output.metrics["eval_loss"]))
          if rpeft_test_losses:
              output.metrics["eval_loss"] = rpeft_test_losses.pop(0)
          state = get_peft_model_state_dict(self.model, save_embedding_layers=False)
          rpeft_test_weights.append({name: tensor.detach().clone() for name, tensor in state.items()})
          rpeft_test_devices.extend(str(parameter.device) for parameter in self.model.parameters())
          return output
      transformers.Trainer.evaluation_loop = rpeft_test_controlled_loop
      def rpeft_test_same(path, epoch):
          import torch
          from safetensors.torch import load_file
          saved = load_file(path)
          kept = rpeft_test_weights[epoch - 1]
          assert saved.keys() == kept.keys(), sorted(saved.keys() ^ kept.keys())
          return all(torch.equal(tensor, kept[name]) for name, tensor in saved.items())
      def rpeft_test_shapes(path):
          from safetensors.torch import load_file
          return {name: list(tensor.shape) for name, tensor in load_file(path).items()}
    PYTHON
  end

  # The text of the examples each Trainer is given to train on, and to evaluate.
  def record_datasets
    PyCall.exec(<<~PYTHON)
      import json
      rpeft_test_datasets = []
      if "rpeft_test_init" not in globals():
          rpeft_test_init = transformers.Trainer.__init__
      def rpeft_test_recording_init(self, *args, **kwargs):
          from rpeft_backend import _models
          tokenizer = _models.load_tokenizer("#{TINY_QWEN2}")
          for name in ("train_dataset", "eval_dataset"):
              rpeft_test_datasets.append([tokenizer.decode(example["input_ids"], skip_special_tokens=True) for example in kwargs[name]])
          rpeft_test_init(self, *args, **kwargs)
      transformers.Trainer.__init__ = rpeft_test_recording_init
    PYTHON
  end

  def training(adapter, *keys)
    JSON.parse(File.read(File.join(adapter.path, 'rpeft_metadata.json')))['training'].values_at(*keys)
  end

  def assert_saved_weights_are_those_of_epoch(epoch, adapter)
    assert saved_weights_equal_those_of_epoch?(epoch, adapter), "the adapter saved is not the one of epoch #{epoch}"
  end

  def saved_weights_equal_those_of_epoch?(epoch, adapter)
    PyCall.eval('rpeft_test_same').call(File.join(adapter.path, 'adapter_model.safetensors'), epoch)
  end

  def weights(adapter)
    PyCall.eval('rpeft_test_shapes').call(File.join(adapter.path, 'adapter_model.safetensors')).to_h
  end

  # As in test_lora_integration.rb: a base model that has yet to learn the token its chat template ends a turn with.
  def base_style_qwen2(tied: false)
    transformers = PyCall.import_module('transformers')
    path = File.join(@workdir, "base-style-qwen2-#{tied}")
    tokenizer = transformers.AutoTokenizer.from_pretrained(TINY_QWEN2)
    tokenizer.eos_token = '<|endoftext|>'
    tokenizer.save_pretrained(path)
    model = transformers.AutoModelForCausalLM.from_pretrained(TINY_QWEN2, tie_word_embeddings: tied)
    model.generation_config.eos_token_id = ENDOFTEXT
    PyCall.setattr(model.get_output_embeddings, :weight, model.get_input_embeddings.weight) if tied
    model.save_pretrained(path)
    path
  end
end
