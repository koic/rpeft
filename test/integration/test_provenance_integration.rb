# frozen_string_literal: true

require 'test_helper'

# Trains a tiny model for real, on CPU, to see that the records of where an adapter comes from are true; see
# test_lora_integration.rb for what the environment needs.
class TestProvenanceIntegration < Minitest::Test
  TINY_LLAMA = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
  RECORDS = Array.new(8) { |i| {instruction: "Question number #{i}", output: "Answer #{i}"} }.freeze
  RUN = {epochs: 2, batch_size: 2, max_length: 64, device: :cpu, checkpoints: true, provenance: true}.freeze

  def setup
    skip('set RPEFT_INTEGRATION=1 to run integration tests') unless ENV['RPEFT_INTEGRATION'] == '1'

    RPEFT.backend = nil
    RPEFT.check
    @workdir = File.realpath(Dir.mktmpdir('rpeft_integration'))
    @data = write('train.jsonl', RECORDS)
    @test = write('test.jsonl', RECORDS.first(2))
    define_python_helpers
  end

  def teardown
    PyCall.exec('_models.load_tokenizer_and_model = rpeft_test_provenance_original') if @workdir
    RPEFT.backend = nil
    FileUtils.remove_entry(@workdir) if @workdir
  end

  def test_records_the_commit_and_the_data_of_a_run_and_of_the_one_before
    adapter = train('adapter', eval_dataset: @test)
    commit = adapter.metadata['base_model_revision']

    assert_equal PyCall.eval('rpeft_test_provenance_commit').call(TINY_LLAMA), commit
    assert_equal [commit], PyCall.eval('rpeft_test_provenance_loaded').to_a
    assert_equal [sha256(@data), 8, 'test.jsonl', sha256(@test)], adapter.metadata['training'].values_at('dataset_sha256', 'examples', 'eval_dataset', 'eval_dataset_sha256')

    further = adapter.train(dataset: @test, output_dir: File.join(@workdir, 'further'), **RUN)
    run = further.metadata.dig('training', 'earlier_runs').first

    assert_equal [commit, sha256(@data), 8], run.values_at('base_model_revision', 'dataset_sha256', 'examples')

    further.evaluate(@test, max_new_tokens: 2, device: :cpu, record: true, provenance: true)

    assert_equal [commit] * 3, PyCall.eval('rpeft_test_provenance_loaded').to_a

    entry = RPEFT::LoRA::Adapter.load(further.path).metadata['evaluations'].last

    assert_equal [TINY_LLAMA, commit, sha256(@test), 2], entry.values_at('base_model', 'base_model_revision', 'dataset_sha256', 'examples')
  end

  # The name is made to stand for the second commit once the first was resolved, as by another process.
  def test_loads_the_commit_it_records_and_records_none_for_a_directory
    first = PyCall.eval('rpeft_test_provenance_commit').call(TINY_LLAMA)
    commit, loaded, moved = PyCall.eval('rpeft_test_provenance_moved').call(File.join(@workdir, 'hub'), TINY_LLAMA, first).to_a

    assert_equal first, commit
    assert_equal([0.0, 1.0], [loaded, moved].map { |value| value.round(3) })

    directory = File.join(@workdir, 'model')
    PyCall.eval('rpeft_test_provenance_copy').call(TINY_LLAMA, directory)

    assert_nil train('local', model: directory).metadata.fetch('base_model_revision')
  end

  def test_a_resumed_run_claims_only_what_held_from_its_start
    interrupt('same')

    assert_equal [sha256(@data), nil, []], provenance(train('same', eval_dataset: @test, resume: true, epochs: 3))

    before = sha256(@data)
    interrupt('other')
    write('train.jsonl', RECORDS.reverse)
    interrupt('other', epochs: 3, after: 2, resume: true)
    other = train('other', eval_dataset: @test, epochs: 3, resume: true)

    refute_equal before, sha256(@data)
    refute_includes other.metadata['training'], 'dataset_sha256'
    assert_equal [sha256(@test), []], other.metadata['training'].values_at('eval_dataset_sha256', 'earlier_runs')
    assert_includes other.metadata, 'base_model_revision'
  end

  def test_a_checkpoint_without_the_record_leaves_it_unknown
    interrupt('older')
    file = Dir.glob(File.join(@workdir, 'older', '.trainer', 'checkpoint-*', 'trainer_state.json')).first
    state = JSON.parse(File.read(file))

    refute_nil state['stateful_callbacks'].delete('TrainingProvenance')
    File.write(file, JSON.generate(state))
    adapter = train('older', eval_dataset: @test, resume: true)

    refute_includes adapter.metadata, 'base_model_revision'
    assert_empty adapter.metadata['training'].keys & %w(dataset_sha256 eval_dataset_sha256)
    assert_nil adapter.metadata['training'].fetch('earlier_runs')
  end

  def test_names_no_data_unless_asked
    source = train('source', epochs: 1)
    further = source.train(dataset: @data, eval_dataset: @test, output_dir: File.join(@workdir, 'further'), **RUN, provenance: false)
    interrupt('plain', provenance: false)

    [further.path, File.join(@workdir, 'plain')].each do |dir|
      files = Dir.glob('**/*', File::FNM_DOTMATCH, base: dir).map { |name| File.join(dir, name) }.select { |file| File.file?(file) }

      assert_empty(files.select { |file| File.binread(file).match?(/train\.jsonl|test\.jsonl|#{sha256(@data)}|#{sha256(@test)}/) })
    end

    resumed = train('plain', eval_dataset: @test, resume: true)

    assert_empty resumed.metadata['training'].keys & RPEFT::LoRA::Provenance::DATA_KEYS, 'the checkpoint does not tell what the run began with'
    assert_equal [], resumed.metadata['training']['earlier_runs']
  end

  # The weights are those of the checkpoint, whatever resumes it.
  def test_the_runs_before_are_unknown_when_a_run_is_resumed_another_way
    source = train('source', epochs: 1)
    assert_raises(ArgumentError) do
      source.train(dataset: @data, eval_dataset: @test, output_dir: File.join(@workdir, 'crossed'), **RUN) { |progress| raise ArgumentError if progress.eval_loss }
    end
    crossed = train('crossed', eval_dataset: @test, resume: true)

    assert_equal [false, nil], crossed.metadata['training'].values_at('continued', 'earlier_runs')

    further = crossed.train(dataset: @test, output_dir: File.join(@workdir, 'further'), **RUN)

    assert_equal([{}, 'train.jsonl'], further.metadata.dig('training', 'earlier_runs').then { |runs| [runs.first, runs.last['dataset']] })
  end

  private

  def train(name, model: TINY_LLAMA, **options, &block)
    RPEFT::LoRA.train(model: model, dataset: @data, output_dir: File.join(@workdir, name), rank: 2, **RUN, **options, &block)
  end

  # Ends a run with the given epoch, whose checkpoint is still saved.
  def interrupt(name, after: 1, **options)
    assert_raises(ArgumentError) do
      train(name, eval_dataset: @test, **options) { |progress| raise ArgumentError if progress.eval_loss && progress.epoch >= after }
    end
    assert_path_exists File.join(@workdir, name, '.trainer', "checkpoint-#{after * 4}")
  end

  def provenance(adapter)
    training = adapter.metadata['training']

    [training['dataset_sha256'], training['best_epoch'], training['earlier_runs']]
  end

  def write(name, records)
    path = File.join(@workdir, name)
    File.write(path, records.map { |record| "#{JSON.generate(record)}\n" }.join)
    path
  end

  def sha256(path)
    Digest::SHA256.file(path).hexdigest
  end

  def define_python_helpers
    PyCall.exec(<<~PYTHON)
      import os
      import shutil
      from huggingface_hub import constants, try_to_load_from_cache
      from rpeft_backend import _models

      rpeft_test_provenance_original = _models.load_tokenizer_and_model
      rpeft_test_provenance_loaded = []

      def rpeft_test_provenance_load(*args, **options):
          rpeft_test_provenance_loaded.append(options.get("revision"))
          return rpeft_test_provenance_original(*args, **options)

      _models.load_tokenizer_and_model = rpeft_test_provenance_load

      def rpeft_test_provenance_commit(name):
          return os.path.basename(os.path.dirname(try_to_load_from_cache(name, "config.json")))

      def rpeft_test_provenance_copy(name, directory):
          tokenizer, model = _models.load_tokenizer_and_model(name, dtype="float32", device="cpu")
          tokenizer.save_pretrained(directory)
          model.save_pretrained(directory)

      def rpeft_test_provenance_moved(hub, source, first):
          second = "f" * 40
          repository = os.path.join(hub, "models--someone--tiny")
          reference = os.path.join(repository, "refs", "main")
          os.makedirs(os.path.dirname(reference))
          for shift, commit in enumerate((first, second)):
              directory = os.path.join(repository, "snapshots", commit)
              tokenizer, model = _models.load_tokenizer_and_model(source, dtype="float32", device="cpu")
              for parameter in model.parameters():
                  parameter.data.fill_(float(shift))
              tokenizer.save_pretrained(directory)
              model.save_pretrained(directory)

          def point(commit):
              with open(reference, "w") as f:
                  f.write(commit)

          def value(**options):
              model = _models.load_tokenizer_and_model("someone/tiny", dtype="float32", device="cpu", **options)[1]
              return float(next(model.parameters()).flatten()[0])

          originals = constants.HF_HUB_CACHE, constants.HF_HUB_OFFLINE
          constants.HF_HUB_CACHE, constants.HF_HUB_OFFLINE = hub, True
          try:
              point(first)
              commit = _models.commit("someone/tiny")
              point(second)
              return [commit, value(revision=commit), value()]
          finally:
              constants.HF_HUB_CACHE, constants.HF_HUB_OFFLINE = originals
    PYTHON
  end
end
