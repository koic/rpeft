# frozen_string_literal: true

require 'test_helper'

class TestLoRASearch < RPEFTTest
  # Answers a run with the loss given for its settings, or raises the error given for it, and leaves weights to know it by.
  class SearchBackend < FakeBackend
    attr_reader :directories

    def initialize(outcomes)
      super()
      @outcomes = outcomes
      @directories = []
    end

    def train_lora(config, detached: false, &block)
      raise 'the search trains detached' unless detached

      @directories << config['output_dir']
      result = super
      outcome = @outcomes.fetch(config.dig('lora', 'r'))
      raise outcome if outcome.is_a?(Exception)

      File.write(File.join(config['output_dir'], 'weights'), config.dig('lora', 'r').to_s)
      result.merge('eval_loss' => outcome)
    end
  end

  def setup
    super
    @workdir = File.realpath(Dir.mktmpdir('rpeft_test'))
    @output = File.join(@workdir, 'best')
    @temporary = Dir.children(Dir.tmpdir)
  end

  def teardown
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_keeps_the_adapter_of_the_lowest_loss
    seen = []
    search = search({4 => 2.0, 8 => 1.0, 16 => 1.5}) { |trial|
      seen << [trial.options, trial.eval_loss, kept]

      assert_empty Dir.glob(File.join(@workdir, '.rpeft-search-*', '{trial,former}*')), 'no other adapter is left on the disk'
    }

    assert_equal [[{rank: 4}, 2.0, '4'], [{rank: 8}, 1.0, '8'], [{rank: 16}, 1.5, '8']], seen
    assert_equal({rank: 8}, search.best.options)
    assert_equal [@output, 8, 'fake/model'], [search.adapter.path, search.adapter.rank, search.adapter.base_model]
    assert_equal search.trials[1], search.best
    assert_equal 1.0, search.best.metadata.dig('training', 'eval_loss')
    refute(search.trials.any?(&:failed?))
    assert_only_the_best_is_left
  end

  def test_tries_every_combination_the_last_varying_fastest
    search = search({4 => 1.0, 8 => 1.0}, grid: {rank: [4, 8], learning_rate: [1e-4, 2e-4]}, epochs: 7)

    assert_equal([[4, 1e-4], [4, 2e-4], [8, 1e-4], [8, 2e-4]], payloads.map { |sent| [sent.dig('lora', 'r'), sent['learning_rate']] })
    assert_equal [7], payloads.map { |sent| sent['epochs'] }.uniq
    assert_equal({rank: 4, learning_rate: 1e-4}, search.best.options, 'the earlier of equals')
  end

  # So the defaults the search knows are those train states in its signature.
  def test_a_trial_sends_what_training_sends
    options = {eval_split: 0.5, target_modules: 'ALL-LINEAR', device: :mps}
    search({8 => 1.0}, grid: {rank: [8]}, **options)
    trial = payloads.last
    RPEFT.backend = @backend = FakeBackend.new
    RPEFT::LoRA.train(model: 'fake/model', dataset: records, output_dir: File.join(@workdir, 'plain'), **options)

    assert_equal payloads.last.except('dataset_path', 'output_dir'), trial.except('dataset_path', 'output_dir')
  end

  def test_goes_on_past_a_trial_that_fails
    failure = RPEFT::TrainingError.new('out of memory')
    search = search({4 => failure, 8 => nil, 16 => 3.0})
    failed, diverged, best = search.trials

    assert_equal [true, true, false], search.trials.map(&:failed?)
    assert_same failure, failed.error
    assert_nil failed.metadata
    assert_match(/not finite/, diverged.error.message)
    assert_equal best, search.best
    assert_only_the_best_is_left
  end

  def test_raises_the_last_error_when_every_trial_fails
    error = assert_raises(RPEFT::TrainingError) { search({4 => RPEFT::TrainingError.new('first'), 8 => RPEFT::TrainingError.new('second')}, grid: {rank: [4, 8]}) }

    assert_equal 'second', error.message
    assert_nothing_is_left
  end

  def test_ends_at_an_error_that_would_come_again
    [RPEFT::ModelLoadError, RPEFT::DependencyError, RPEFT::DatasetError].each do |error_class|
      assert_raises(error_class) do
        search({4 => error_class.new('no'), 8 => 1.0, 16 => 1.0})
      end
      assert_equal 1, payloads.size
    end
    assert_nothing_is_left
  end

  def test_leaves_the_best_so_far_when_it_is_ended
    [Interrupt, ArgumentError].each do |error_class|
      FileUtils.rm_rf(@output)
      ended = ->(trial) { raise error_class if trial.options == {rank: 8} }
      assert_raises(error_class) do
        search({4 => 1.0, 8 => 2.0, 16 => 0.5}, &ended)
      end

      assert_equal '4', kept
      assert_only_the_best_is_left
    end
  end

  def test_an_interrupt_waits_for_the_best_to_be_in_place
    main = Thread.current
    interrupting_renames do
      main.raise(Interrupt)
    end
    assert_raises(Interrupt) do
      search({4 => 2.0, 8 => 1.0, 16 => 0.5})
    end

    assert_equal '4', kept
    assert_only_the_best_is_left
  ensure
    restore_renames
  end

  def test_puts_the_former_best_back_when_the_new_one_cannot_take_its_place
    # The first adapter goes there in the first rename; for the second, the former leaves and the new one comes.
    failing_renames(3)
    error = assert_raises(RPEFT::Error) { search({4 => 2.0, 8 => 1.0, 16 => 0.5}) }

    assert_match(/the adapter could not be put at #{@output}: .*no room/, error.message)
    assert_equal '4', kept
    assert_only_the_best_is_left
  ensure
    restore_renames
  end

  def test_says_where_the_former_best_is_when_it_cannot_be_put_back
    failing_renames(3, 4)
    error = assert_raises(RPEFT::Error) { search({4 => 2.0, 8 => 1.0, 16 => 0.5}) }
    former = error.message[/the best one so far is at (.+)\z/, 1]

    assert_equal '4', File.read(File.join(former, 'weights'))
    assert_path_exists File.join(former, 'rpeft_metadata.json')
  ensure
    restore_renames
  end

  def test_takes_a_new_or_an_empty_output_directory_alone
    FileUtils.mkdir_p(@output)
    search({4 => 1.0}, grid: {rank: [4]})

    assert_equal '4', kept
    ['weights', '.trainer/checkpoint-1/x', 'train.jsonl'].each do |name|
      FileUtils.rm_rf(@output)
      file = File.join(@output, name)
      FileUtils.mkdir_p(File.dirname(file))
      File.write(file, 'mine')

      assert_refused(/is not empty/)
      assert_equal 'mine', File.read(file)
    end
  end

  def test_refuses_to_replace_the_current_directory
    FileUtils.mkdir_p(@output)
    Dir.chdir(@output) do
      ['.', @output].each do |output|
        assert_refused(/is the current directory/, output_dir: output)
      end

      assert_equal @output, Dir.pwd
    end
  end

  def test_refuses_an_output_directory_that_is_a_link_to_nothing
    File.symlink(File.join(@workdir, 'none'), @output)

    assert_refused(/is not empty/)
  end

  # Transformers takes a directory of the name of a Hub id for the model.
  def test_refuses_the_place_the_base_model_would_have
    link = File.join(@workdir, 'link')
    Dir.chdir(@workdir) do
      File.symlink(@workdir, link)
      ['fake/model', 'fake/model/best', File.join(link, 'fake/model')].each do |output|
        assert_refused(%r|would be taken for the base model fake/model|, output_dir: output)
      end

      refute_path_exists File.join(@workdir, 'fake')
      assert_equal File.join(@workdir, 'fake/other'), search({4 => 1.0}, grid: {rank: [4]}, output_dir: 'fake/other').adapter.path
    end
  end

  def test_trains_the_layers_that_train_does
    search({4 => 1.0, 8 => 2.0, 16 => 3.0})

    assert_equal(%w(all-linear), payloads.map { |sent| sent['lora']['target_modules'] }.uniq)
  end

  def test_without_an_output_directory_the_best_is_in_a_temporary_one
    adapter = search({4 => 1.0, 8 => 2.0, 16 => 3.0}, output_dir: nil).adapter

    assert_equal '4', File.read(File.join(adapter.path, 'weights'))
    assert_equal 0o700, File.stat(adapter.path).mode & 0o777
    assert_equal [File.basename(adapter.path)], left_in_the_temporary_directory
    FileUtils.rm_rf(adapter.path)

    assert_raises(Interrupt) do
      search({4 => 1.0, 8 => 1.0, 16 => 1.0}, output_dir: nil) { raise Interrupt }
    end
    assert_nothing_is_left
  end

  def test_every_trial_sees_the_data_of_the_first
    file = File.join(@workdir, 'train.jsonl')
    File.write(file, %({"text":"before"}\n))
    search = search({4 => 1.0, 8 => 1.0, 16 => 1.0}, dataset: file, eval_dataset: file, eval_split: nil, provenance: true) { File.write(file, %({"text":"after"}\n)) }

    assert_equal [%({"text":"before"}\n)], payloads.flat_map { |sent| @backend.datasets.values_at(sent['dataset_path'], sent['eval_dataset_path']) }.flatten.uniq
    assert_equal 'train.jsonl', search.best.metadata.dig('training', 'dataset')
    assert_empty left_in_the_temporary_directory
  end

  def test_reads_an_enumerable_once_and_leaves_a_dataset_to_the_caller
    reads = 0
    once = Enumerator.new do |yielder|
      reads += 1
      records.each { |record| yielder << record }
    end
    search({4 => 1.0, 8 => 1.0, 16 => 1.0}, dataset: once)

    assert_equal 1, reads
    dataset = RPEFT::Dataset.from_records(records)
    FileUtils.rm_rf(@output)
    search({4 => 1.0, 8 => 1.0, 16 => 1.0}, dataset: dataset)

    assert_equal [['completion', :instruction]], payloads.map { |sent| [sent['dataset_format'], dataset.format] }.uniq
    assert_path_exists dataset.path
  ensure
    dataset&.discard
  end

  def test_refuses_what_it_could_not_finish_with_before_it_starts
    {
      {grid: {}} => /grid must be a Hash/, {grid: {rank: 8}} => /grid must be a Hash/, {grid: {rank: []}} => /grid must be a Hash/, {grid: {rank: [8, 8]}} => /grid must be a Hash/,
      {grid: {max_length: [64, 128]}} => /not :max_length/, {grid: {batch_size: [1, 2]}} => /not :batch_size/, {rank: 8} => /rank is given both/,
      {eval_split: nil} => /requires an eval_dataset: or eval_split:/, {eval_split: 2.0} => /eval_split must be a Float/, {eval_dataset: [{text: 'a'}]} => /cannot be combined/,
      {early_stopping_patience: 0} => /early_stopping_patience/, {device: :tpu} => /unknown device/, {seed: -1} => /seed/, {epochs: 0} => /epochs/,
      {grid: {rank: [8, 0]}} => /rank must be a positive Integer/, {grid: {dropout: [0.1, 1.0]}} => /dropout/, {grid: {target_modules: ['all-linear', []]}} => /target_modules/,
      {grid: {learning_rate: [1e-4, Float::INFINITY]}} => /learning_rate must be a positive number/, {grid: {alpha: [16, Rational(3, 2)]}} => /alpha/, {grid: {alpha: [16, Complex(8, 0)]}} => /alpha/
    }.each { |options, message| assert_refused(message, **options) }
  end

  def test_refuses_options_it_does_not_have
    [{checkpoints: true}, {resume: true}, {scorer: 1}].each do |options|
      error = assert_raises(ArgumentError) { search({4 => 1.0}, **options) }

      assert_match(/unknown keyword: :#{options.keys.first}/, error.message)
    end
  end

  def test_training_refuses_the_numbers_python_would_not_get
    [Float::INFINITY, Rational(3, 2), Complex(8, 0)].each do |number|
      assert_raises(RPEFT::ConfigurationError) { RPEFT::LoRA.train(model: 'fake/model', dataset: records, alpha: number) }
    end
  end

  private

  def search(outcomes, grid: {rank: [4, 8, 16]}, dataset: records, eval_split: 0.5, output_dir: @output, **options, &block)
    RPEFT.backend = @backend = SearchBackend.new(outcomes)
    RPEFT::LoRA.search(model: 'fake/model', dataset: dataset, grid: grid, eval_split: eval_split, output_dir: output_dir, **options, &block)
  end

  def records
    [{instruction: 'a', output: 'b'}, {instruction: 'c', output: 'd'}]
  end

  def payloads
    @backend.calls.filter_map { |name, config| config if name == :train_lora }
  end

  def kept
    File.read(File.join(@output, 'weights'))
  end

  def assert_refused(message, **options)
    error = assert_raises(RPEFT::ConfigurationError, options.inspect) { search({4 => 1.0, 8 => 1.0, 16 => 1.0}, **options) }

    assert_match(message, error.message)
    assert_empty @backend.calls
    assert_empty(Dir.children(@workdir).grep(/\A\.rpeft-search-/))
  end

  def assert_only_the_best_is_left
    assert_equal ['best'], Dir.children(@workdir)
    assert_empty left_in_the_temporary_directory
  end

  def assert_nothing_is_left
    assert_empty Dir.children(@workdir)
    assert_empty left_in_the_temporary_directory
  end

  def left_in_the_temporary_directory
    (Dir.children(Dir.tmpdir) - @temporary).grep(/rpeft-/)
  end

  # Fails the renames of these numbers, counted from 1.
  def failing_renames(*numbers)
    count = 0
    replace_rename do |original, from, to|
      count += 1
      raise Errno::ENOSPC, 'no room' if numbers.include?(count)

      original.call(from, to)
    end
  end

  def interrupting_renames
    replace_rename do |original, from, to|
      yield
      original.call(from, to)
    end
  end

  def replace_rename(&replacement)
    @rename = original = File.method(:rename)
    silently { File.define_singleton_method(:rename) { |from, to| replacement.call(original, from, to) } }
  end

  def restore_renames
    original = @rename
    silently { File.define_singleton_method(:rename) { |from, to| original.unbind.bind_call(File, from, to) } } if original
  end

  def silently
    verbose = $VERBOSE
    $VERBOSE = nil
    yield
  ensure
    $VERBOSE = verbose
  end
end
