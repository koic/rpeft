# frozen_string_literal: true

require 'test_helper'

class TestCLILoRAShow < RPEFTTest
  DIGEST = ('0123456789abcdef' * 4).freeze
  TRAINING = {
    'continued' => false, 'earlier_runs' => [], 'dataset' => 'train.jsonl', 'dataset_sha256' => DIGEST, 'examples' => 1000, 'dataset_format' => 'instruction',
    'epochs' => 3, 'learning_rate' => 0.0002, 'eval_dataset' => nil, 'eval_dataset_sha256' => nil, 'eval_loss' => nil, 'train_loss' => 0.500049
  }.freeze
  METADATA = {
    'rpeft_version' => '0.22.0', 'base_model' => 'fake/base', 'base_model_revision' => 'c' * 40, 'lora' => {'rank' => 8, 'target_modules' => %w(q_proj v_proj)}, 'training' => TRAINING
  }.freeze
  EVALUATION = {
    'evaluated_at' => '2026-12-30T10:00:00+09:00', 'base_model' => 'fake/base', 'base_model_revision' => 'c' * 40, 'dataset' => 'test.jsonl', 'dataset_sha256' => DIGEST,
    'examples' => 200, 'passed' => 178, 'baseline_passed' => 1, 'scorer' => 'exact match'
  }.freeze

  def setup
    super
    @workdir = File.realpath(Dir.mktmpdir('rpeft_test'))
  end

  def teardown
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_shows_what_an_adapter_records
    status, out, err = show(adapter(METADATA.merge('evaluations' => [EVALUATION])))

    assert_equal [0, ''], [status, err]
    assert_equal <<~OUT, out
      Base model:           fake/base
      Base model revision:  #{'c' * 40}
      Rank:                 8
      Target modules:       q_proj, v_proj
      Dataset:              train.jsonl
      Dataset SHA-256:      #{DIGEST}
      Examples:             1000
      Dataset format:       instruction
      Epochs:               3
      Learning rate:        0.0002
      Train loss:           0.5
      RPEFT version:        0.22.0
      Evaluated:            178/200 (89%) on test.jsonl, base model 1/200 (1%), exact match, SHA-256 0123456789ab, 2026-12-30
    OUT
    assert_empty @backend.calls
  end

  def test_shows_the_runs_before_and_the_base_model_evaluated_with
    runs = [{}, {'dataset' => 'first.jsonl', 'examples' => 80, 'epochs' => 10, 'dataset_sha256' => DIGEST}, {'epochs' => 1}, {'dataset' => nil, 'epochs' => 2}]
    evaluations = [
      {'base_model' => 'other/base', 'base_model_revision' => 'd' * 40}, {'base_model_revision' => 'e' * 40}, {'base_model' => nil, 'base_model_revision' => nil, 'scorer' => 'custom'}
    ].map { |entry| EVALUATION.merge(entry) }
    _status, out, = show(adapter(METADATA.merge('training' => TRAINING.merge('earlier_runs' => runs), 'evaluations' => evaluations)))

    assert_equal(['Earlier run: not recorded', 'Earlier run: first.jsonl, 80 examples, 10 epochs, SHA-256 0123456789ab', 'Earlier run: a dataset not recorded, 1 epoch',
                  'Earlier run: a dataset without a file name, 2 epochs'],
                 out.lines(chomp: true).grep(/^Earlier run/).map { |line| line.squeeze(' ') })
    assert_equal(['exact match, with base model other/base at dddddddddddd', 'exact match, with base model fake/base at eeeeeeeeeeee', 'a scorer of its own, with a base model from a directory'],
                 out.lines.grep(/^Evaluated/).map { |line| line[/(?:exact match|a scorer of its own).*(?=, SHA)/] })
  end

  def test_shows_scores_whose_dataset_is_not_recorded
    _status, out, = show(adapter(METADATA.merge('evaluations' => [EVALUATION.except('dataset', 'dataset_sha256'), EVALUATION.merge('dataset' => nil)])))

    assert_equal(['178/200 (89%) on a dataset not recorded', '178/200 (89%) on a dataset without a file name'], out.lines.grep(/^Evaluated/).map { |line| line[/178.*?(?=,)/] })
  end

  def test_says_what_is_not_recorded
    _status, out, = show(adapter({'base_model' => 'fake/base', 'training' => {'continued' => true, 'dataset' => 'a.jsonl'}}))

    assert_equal "Base model:    fake/base\nDataset:       a.jsonl\nNot recorded:  base model revision, dataset SHA-256, examples, eval dataset SHA-256, earlier runs (training with --provenance records what tells of the datasets)\n", out

    _status, out, = show(adapter(nil))

    assert_includes out, "Base model:    peft/base\nRank:          4\n"
    assert_includes out, 'Not recorded:  base model revision, dataset SHA-256'
  end

  def test_shows_only_what_differs_from_an_earlier_adapter
    older = adapter({'base_model' => 'fake/base', 'base_model_revision' => nil, 'lora' => METADATA['lora'], 'training' => TRAINING.merge('epochs' => 10, 'eval_loss' => 0.25).except('examples', 'eval_dataset')})
    status, out, = show(adapter(METADATA), '--against', older)

    assert_equal 0, status
    assert_equal <<~OUT, out
      Base model revision:  none -> cccccccccccc
      Examples:             not recorded -> 1000
      Epochs:               10 -> 3
      Eval dataset:         not recorded -> none
      Eval loss:            0.25 -> none
      RPEFT version:        not recorded -> 0.22.0
    OUT

    _status, out, = show(older, '--against', older)

    assert_equal "No difference in what the adapters record\n", out
  end

  def test_shows_what_differs_in_the_runs_before
    run = {'dataset' => 'a.jsonl', 'examples' => 8, 'epochs' => 3, 'seed' => 1, 'dataset_sha256' => DIGEST}
    former, latter = [
      [run, run, {}, run], [run, run.except('epochs').merge('seed' => 2, 'dataset_sha256' => 'f' * 64), run]
    ].map { |runs| adapter(METADATA.merge('training' => TRAINING.merge('earlier_runs' => runs))) }
    _status, out, = show(latter, '--against', former)

    assert_equal <<~OUT, out
      Earlier run 2:  epochs 3 -> not recorded, seed 1 -> 2, dataset SHA-256 0123456789ab -> ffffffffffff
      Earlier run 3:  not recorded -> a.jsonl, 8 examples, 3 epochs, SHA-256 0123456789ab
      Earlier run 4:  a.jsonl, 8 examples, 3 epochs, SHA-256 0123456789ab -> none
    OUT

    unknown = adapter(METADATA.merge('training' => TRAINING.merge('earlier_runs' => nil)))
    _status, out, = show(latter, '--against', unknown)

    assert_match(/\AEarlier runs:  not recorded -> a.jsonl, 8 examples/, out)
  end

  def test_keeps_what_it_shows_on_one_line
    training = TRAINING.merge('dataset' => "a\nRank:\t1\e[2J", 'earlier_runs' => [{'dataset' => "b\nc"}])
    evaluations = [EVALUATION.merge('dataset' => "d\ne", 'evaluated_at' => "\n\n", 'examples' => 'x'), 7]
    _status, out, = show(adapter(METADATA.merge('training' => training, 'evaluations' => evaluations)))

    assert_includes out, "Dataset:              a\\nRank:\\t1\\x1B[2J\n"
    assert_includes out, "Earlier run:          b\\nc\n"
    assert_match(%r|^Evaluated: +178/x on d\\ne, .*, \\n\\n$|, out)
  end

  def test_requires_an_adapter
    status, _out, err = run_cli(%w(lora show))

    assert_equal 2, status
    assert_includes err, '--adapter'
    assert_includes run_cli(%w(lora))[1], 'show    Show what a LoRA adapter was trained on'
  end

  private

  def show(*options)
    run_cli(['lora', 'show', '--adapter', *options])
  end

  def adapter(metadata)
    dir = Dir.mktmpdir('adapter', @workdir)
    File.write(File.join(dir, 'adapter_config.json'), JSON.generate('peft_type' => 'LORA', 'base_model_name_or_path' => 'peft/base', 'r' => 4))
    File.write(File.join(dir, 'rpeft_metadata.json'), JSON.generate(metadata)) if metadata
    dir
  end
end
