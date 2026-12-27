# frozen_string_literal: true

require 'test_helper'

# Searches the options of training for real, on CPU with a tiny model; see test_lora_integration.rb for what the
# environment needs.
class TestSearchIntegration < Minitest::Test
  TINY_LLAMA = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
  EXAMPLES = Array.new(6) { |i| {text: "Ruby example number #{i} is a line of its own."} }.freeze
  RUN = {model: TINY_LLAMA, dataset: EXAMPLES, eval_split: 0.34, epochs: 2, batch_size: 2, max_length: 64, device: :cpu}.freeze

  def setup
    skip('set RPEFT_INTEGRATION=1 to run integration tests') unless ENV['RPEFT_INTEGRATION'] == '1'

    RPEFT.backend = nil
    RPEFT.check
    @workdir = File.realpath(Dir.mktmpdir('rpeft_integration'))
    define_python_helpers
  end

  def teardown
    PyCall.exec('rpeft_test_search_restore()') if @workdir
    RPEFT.backend = nil
    FileUtils.remove_entry(@workdir) if @workdir
  end

  def test_finds_the_run_of_the_lower_loss_and_keeps_it
    rates = [1e-3, 5e-2]
    alone = rates.map { |rate| RPEFT::LoRA.train(**RUN, learning_rate: rate, output_dir: File.join(@workdir, "alone-#{rate}")) }
    losses = alone.map { |adapter| adapter.metadata.dig('training', 'eval_loss') }

    refute_equal(*losses)

    search = RPEFT::LoRA.search(**RUN, grid: {learning_rate: rates}, output_dir: File.join(@workdir, 'best'))
    expected = alone[losses.index(losses.min)]

    assert_equal losses, search.trials.map(&:eval_loss)
    assert_equal losses.min, search.best.eval_loss
    assert_equal weights(expected), weights(search.adapter)
    assert_equal settings(expected), settings(search.adapter)
    assert_equal expected.generate('Ruby', max_new_tokens: 4, device: :cpu), search.adapter.generate('Ruby', max_new_tokens: 4, device: :cpu)
    assert_equal ['best'], Dir.children(@workdir) - alone.map { |adapter| File.basename(adapter.path) }
  end

  def test_the_command_finds_what_the_method_does
    dataset = File.join(@workdir, 'train.jsonl')
    File.write(dataset, EXAMPLES.map { |example| "#{JSON.generate(example)}\n" }.join)
    found = RPEFT::LoRA.search(**RUN, dataset: dataset, grid: {learning_rate: [1e-3, 5e-2]}, output_dir: File.join(@workdir, 'method'))
    out = StringIO.new
    status = RPEFT::CLI.run(
      ['lora', 'search', '--model', TINY_LLAMA, '--dataset', dataset, '--eval-split', '0.34', '--epochs', '2', '--batch-size', '2', '--max-length', '64', '--device', 'cpu',
       '--learning-rate', '1e-3,5e-2', '--output', File.join(@workdir, 'command')], out: out
    )

    assert_equal 0, status
    assert_equal weights(found.adapter), weights(RPEFT::LoRA::Adapter.load(File.join(@workdir, 'command')))
    assert_includes out.string, "Best: --learning-rate #{found.best.options[:learning_rate]}\n"
  end

  # A trial that ran out of memory would take the next with it if it kept its model. What Python would free on its own
  # some time is told apart by turning its automatic collection off.
  def test_no_trial_leaves_its_model_behind
    without_automatic_collection do
      PyCall.exec('rpeft_test_search_failing_rank[0] = 4')
      search = RPEFT::LoRA.search(**RUN, grid: {rank: [4, 2, 3]}, early_stopping_patience: 1)

      assert_equal [true, false, false], search.trials.map(&:failed?)
      assert_match(/out of memory/, search.trials.first.error.message)
      assert_instance_of RPEFT::PythonError, search.trials.first.error.cause
      # As each trial loads its model: how many of those before are alive.
      assert_equal [0, 0, 0], PyCall.eval('rpeft_test_search_alive').to_a
      FileUtils.rm_rf(search.adapter.path)

      # Training on its own keeps it, which shows that the count would tell.
      PyCall.exec('rpeft_test_search_models.clear()')
      error = assert_raises(RPEFT::TrainingError) { RPEFT::LoRA.train(**RUN, rank: 4) }

      assert_equal 1, PyCall.eval('rpeft_test_search_count()')
      refute_nil error.cause
      PyCall.exec('rpeft_test_search_models.clear()')
      FileUtils.rm_rf(RPEFT::LoRA.train(**RUN, rank: 2, early_stopping_patience: 1).path)

      assert_equal 1, PyCall.eval('rpeft_test_search_count()')
    end
  end

  def test_a_run_that_diverges_is_a_failed_trial
    PyCall.exec('rpeft_test_search_diverging_rank[0] = 4')
    [{}, {early_stopping_patience: 1}].each do |options|
      search = RPEFT::LoRA.search(**RUN, **options, grid: {rank: [4, 2]})

      assert_equal [true, false], search.trials.map(&:failed?), options.inspect
      assert_match(/not finite|became nan/, search.trials.first.error.message)
      assert_equal({rank: 2}, search.best.options)
      FileUtils.rm_rf(search.adapter.path)
    end
  end

  private

  def weights(adapter)
    File.binread(File.join(adapter.path, 'adapter_model.safetensors'))
  end

  def settings(adapter)
    training = adapter.metadata['training'].except('duration_seconds')
    [adapter.metadata['lora'], adapter.metadata['base_model'], training]
  end

  def without_automatic_collection
    PyCall.exec('gc.disable()')
    yield
  ensure
    PyCall.exec('gc.enable(); gc.collect()')
  end

  def define_python_helpers
    PyCall.exec(<<~PYTHON)
      import gc
      import weakref
      import accelerate
      import torch
      import transformers
      from rpeft_backend import _models, _training

      rpeft_test_search_models = []
      rpeft_test_search_alive = []
      rpeft_test_search_rank = [None]
      rpeft_test_search_failing_rank = [None]
      rpeft_test_search_diverging_rank = [None]
      rpeft_test_search_originals = (
          _models.load_tokenizer_and_model, _training._apply_lora, accelerate.Accelerator.clip_grad_norm_, transformers.Trainer.prediction_step)

      def rpeft_test_search_count():
          return sum(model() is not None for model in rpeft_test_search_models)

      def rpeft_test_search_load(*args, **kwargs):
          rpeft_test_search_alive.append(rpeft_test_search_count())
          return rpeft_test_search_originals[0](*args, **kwargs)

      def rpeft_test_search_apply(model, lora, *args, **kwargs):
          rpeft_test_search_rank[0] = lora["r"]
          rpeft_test_search_models.append(weakref.ref(model))
          return rpeft_test_search_originals[1](model, lora, *args, **kwargs)

      # Accelerate clips once an update, so this fails in the middle of training.
      def rpeft_test_search_clip(self, *args, **kwargs):
          if rpeft_test_search_rank[0] == rpeft_test_search_failing_rank[0]:
              raise RuntimeError("out of memory")
          return rpeft_test_search_originals[2](self, *args, **kwargs)

      def rpeft_test_search_predict(self, *args, **kwargs):
          loss, logits, labels = rpeft_test_search_originals[3](self, *args, **kwargs)
          if rpeft_test_search_rank[0] == rpeft_test_search_diverging_rank[0]:
              loss = loss * float("nan")
          return loss, logits, labels

      _models.load_tokenizer_and_model = rpeft_test_search_load
      _training._apply_lora = rpeft_test_search_apply
      accelerate.Accelerator.clip_grad_norm_ = rpeft_test_search_clip
      transformers.Trainer.prediction_step = rpeft_test_search_predict

      def rpeft_test_search_restore():
          (_models.load_tokenizer_and_model, _training._apply_lora, accelerate.Accelerator.clip_grad_norm_,
           transformers.Trainer.prediction_step) = rpeft_test_search_originals
    PYTHON
  end
end
