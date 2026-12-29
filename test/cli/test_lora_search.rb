# frozen_string_literal: true

require 'test_helper'

class TestCLILoRASearch < RPEFTTest
  # Answers a run with the loss given for its learning rate, or raises the error given for it.
  class SearchBackend < FakeBackend
    def initialize(outcomes, early: {})
      super()
      @outcomes = outcomes
      @early = early
    end

    def train_lora(config, detached: false, &block)
      result = super
      outcome = @outcomes.fetch(config['learning_rate'], 1.0)
      raise outcome if outcome.is_a?(Exception)

      result.merge('eval_loss' => outcome, **@early)
    end
  end

  def setup
    super
    @workdir = File.realpath(Dir.mktmpdir('rpeft_test'))
    @dataset = File.join(@workdir, 'train.jsonl')
    @output = File.join(@workdir, 'best')
    File.write(@dataset, %({"text":"a"}\n{"text":"b"}\n))
  end

  def teardown
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_tries_each_value_and_keeps_the_best
    respond_with({1e-4 => 2.0, 2e-4 => 1.0, 5e-4 => 1.5})
    status, out, err = search('--learning-rate', '1e-4,2e-4,5e-4', '--rank', '4', '--seed', '7')

    assert_equal [0, ''], [status, err]
    assert_equal <<~OUT, out
      Run 1 of 3, --learning-rate 0.0001: validation loss 2.0000
      Run 2 of 3, --learning-rate 0.0002: validation loss 1.0000
      Run 3 of 3, --learning-rate 0.0005: validation loss 1.5000
      Best: --learning-rate 0.0002
      Adapter saved to #{@output}
    OUT
    assert_equal([[1e-4, 4, 7, 0.5], [2e-4, 4, 7, 0.5], [5e-4, 4, 7, 0.5]], payloads.map { |sent| [sent['learning_rate'], sent.dig('lora', 'r'), sent['seed'], sent['eval_split']] })
    assert_equal 'fake/model', payloads.first['base_model']
  end

  def test_tries_every_combination_in_the_order_the_options_are_given
    _status, out, = search('--rank', '4,8', '--alpha', '8,16')

    assert_equal([[4, 8.0], [4, 16.0], [8, 8.0], [8, 16.0]], payloads.map { |sent| sent['lora'].values_at('r', 'alpha') })
    assert_includes out, 'Run 2 of 4, --rank 4 --alpha 16.0: '

    FileUtils.rm_rf(@output)
    RPEFT.backend = @backend = FakeBackend.new
    search('--alpha', '8,16', '--rank', '4,8')

    assert_equal([[4, 8.0], [8, 8.0], [4, 16.0], [8, 16.0]], payloads.map { |sent| sent['lora'].values_at('r', 'alpha') })
  end

  def test_records_what_tells_of_the_data_only_when_asked
    search('--rank', '4,8')

    refute_match(/train\.jsonl|sha256/, File.read(File.join(@output, 'rpeft_metadata.json')))

    FileUtils.rm_rf(@output)
    search('--rank', '4,8', '--provenance')

    assert_equal ['train.jsonl', Digest::SHA256.file(@dataset).hexdigest],
                 JSON.parse(File.read(File.join(@output, 'rpeft_metadata.json')))['training'].values_at('dataset', 'dataset_sha256')
    assert_equal(2, payloads.last(2).count { |sent| sent['provenance'].key?('dataset_sha256') })
  end

  def test_passes_the_other_options_to_every_run
    validation = File.join(@workdir, 'validation.jsonl')
    File.write(validation, %({"text":"c"}\n))
    run_cli(['lora', 'search', '--model', 'fake/model', '--dataset', @dataset, '--eval-dataset', validation, '--output', @output, '--dropout', '0,0.1', '--epochs', '5',
             '--target-modules', 'q_proj,v_proj', '--early-stopping-patience', '2', '--batch-size', '1', '--gradient-accumulation-steps', '4', '--gradient-checkpointing',
             '--max-length', '64', '--train-on-prompt', '--quantization', 'nf4', '--device', 'cpu'])

    assert_equal([0.0, 0.1], payloads.map { |sent| sent.dig('lora', 'dropout') })
    payloads.each do |sent|
      assert_equal %w(q_proj v_proj), sent.dig('lora', 'target_modules')
      assert_equal [5, 2, 1, 4, true, 64, true, 'nf4', 'cpu'],
                   sent.values_at('epochs', 'early_stopping_patience', 'batch_size', 'gradient_accumulation_steps', 'gradient_checkpointing', 'max_length', 'train_on_prompt',
                                  'quantization', 'device')
      assert sent['eval_dataset_path']
    end
  end

  def test_tells_the_best_epoch_of_each_run
    respond_with({}, early: {'best_epoch' => 4, 'completed_epochs' => 6, 'stopped_early' => true})
    _status, out, = search('--learning-rate', '1e-4,2e-4', '--epochs', '10', '--early-stopping-patience', '2')

    assert_includes out, "validation loss 1.0000 (epoch 4, the lowest; stopped early after epoch 6 of 10)\n"
  end

  def test_takes_numbers_as_training_does
    ['010,0x10', '8,16'].each do |list|
      search('--rank', list)
      FileUtils.rm_rf(@output)
    end

    assert_equal([8, 16, 8, 16], payloads.map { |sent| sent.dig('lora', 'r') })
    list = %w(010 0x10).map { |number|
      run_cli(['lora', 'train', '--model', 'fake/model', '--dataset', @dataset, '--output', File.join(@workdir, number), '--rank', number])
      payloads.last.dig('lora', 'r')
    }

    assert_equal [8, 16], list
  end

  def test_refuses_lists_it_cannot_take
    {
      ['--rank', '4,8,'] => 'empty value: --rank 4,8,', ['--rank', '4,,8'] => 'empty value: --rank 4,,8', ['--rank', ''] => 'empty value: --rank', ['--rank=,'] => 'empty value: --rank=,',
      ['--rank', '4,x'] => 'invalid argument: --rank x', ['--rank', '4,8.5'] => 'invalid argument: --rank 8.5', ['--rank', '010,8'] => 'repeated value: --rank 010,8',
      ['--learning-rate', '1e-4,0.0001'] => 'repeated value: --learning-rate 1e-4,0.0001'
    }.each do |arguments, message|
      assert_usage_error(message, *arguments)
    end
  end

  def test_refuses_what_leaves_nothing_to_compare
    assert_usage_error('give at least one of --rank, --alpha, --dropout, --learning-rate, --epochs several values', '--rank', '8', '--target-modules', 'q_proj,v_proj')
    assert_usage_error('--eval-split cannot be combined with --eval-dataset', '--rank', '4,8', '--eval-dataset', @dataset)

    status, _out, err = run_cli(['lora', 'search', '--model', 'fake/model', '--dataset', @dataset, '--output', @output, '--rank', '4,8'])

    assert_equal 2, status
    assert_match(/\Arpeft: --eval-split or --eval-dataset is required/, err)

    status, _out, err = run_cli(%w(lora search))

    assert_equal 2, status
    assert_match(/\Arpeft: missing required option\(s\): --model, --dataset, --output/, err)
  end

  def test_an_output_directory_in_use_is_an_error
    FileUtils.mkdir_p(@output)
    File.write(File.join(@output, 'mine'), '')
    status, _out, err = search('--rank', '4,8')

    assert_equal 1, status
    assert_match(/\Arpeft: output_dir .* is not empty/, err)
    assert_empty payloads
  end

  def test_a_failed_run_is_told_on_one_line_and_the_search_goes_on
    respond_with({1e-4 => RPEFT::TrainingError.new("out of memory\nBest: --learning-rate 0.0001\e[2J"), 2e-4 => 1.0})
    status, out, = search('--learning-rate', '1e-4,2e-4')

    assert_equal 0, status
    assert_equal ['Run 1 of 2, --learning-rate 0.0001: failed: out of memory\nBest: --learning-rate 0.0001\x1B[2J', 'Run 2 of 2, --learning-rate 0.0002: validation loss 1.0000'],
                 out.lines(chomp: true).first(2)
  end

  def test_no_message_passes_for_a_result_when_every_run_fails
    failure = RPEFT::TrainingError.new("out of memory\nBest: --rank 4\e[2J")
    respond_with({1e-4 => failure, 2e-4 => failure})
    status, out, err = search('--learning-rate', '1e-4,2e-4')

    assert_equal 1, status
    assert_equal "rpeft: no run gave an adapter\n", err
    assert_equal 2, out.lines.size
    assert(out.lines.all? { |line| line.start_with?('Run ') })
    refute_path_exists @output
  end

  def test_an_error_that_ends_the_search_tells_where_the_best_is
    {{2e-4 => RPEFT::ModelLoadError.new('no memory')} => 1, {2e-4 => Interrupt.new} => 130}.each do |outcomes, expected|
      respond_with({1e-4 => 1.0, **outcomes})
      status, out, err = search('--learning-rate', '1e-4,2e-4,5e-4')

      assert_equal expected, status
      assert_equal 1, out.lines.size
      assert_equal ["The best adapter so far is at #{@output}", expected == 1 ? 'rpeft: no memory' : 'Interrupted'], err.lines(chomp: true)
      assert_path_exists File.join(@output, 'rpeft_metadata.json')
      FileUtils.rm_rf(@output)
    end
  end

  def test_the_home_directory_in_the_output_is_followed
    home = Dir.home
    ENV['HOME'] = @workdir
    respond_with({1e-4 => 1.0, 2e-4 => Interrupt.new})
    _status, _out, err = search('--learning-rate', '1e-4,2e-4', '--output', '~/best')

    assert_equal "The best adapter so far is at #{@output}\nInterrupted\n", err
  ensure
    ENV['HOME'] = home
  end

  # Such as when the disk is full, which no command turns into a message of its own.
  def test_an_error_of_the_file_system_tells_where_the_best_is_too
    respond_with({1e-4 => 1.0, 2e-4 => Errno::ENOSPC.new})
    err = StringIO.new

    assert_raises(Errno::ENOSPC) do
      RPEFT::CLI.run(
        ['lora', 'search', '--model', 'fake/model', '--dataset', @dataset, '--eval-split', '0.5', '--output', @output, '--learning-rate', '1e-4,2e-4'],
        out: StringIO.new, err: err
      )
    end
    assert_equal "The best adapter so far is at #{@output}\n", err.string
  end

  def test_an_error_before_any_run_succeeded_tells_of_none
    {RPEFT::ModelLoadError.new('no memory') => 'rpeft: no memory', Interrupt.new => 'Interrupted'}.each do |error, message|
      respond_with({1e-4 => RPEFT::TrainingError.new('failed'), 2e-4 => error})
      _status, _out, err = search('--learning-rate', '1e-4,2e-4')

      assert_equal "#{message}\n", err
    end
  end

  def test_does_not_name_a_place_the_best_adapter_is_not_at
    respond_with({1e-4 => 2.0, 2e-4 => 1.0})
    output = @output
    # As when the best adapter could not be put back.
    @backend.define_singleton_method(:train_lora) do |config, **options, &block|
      if config['learning_rate'] > 1e-4
        FileUtils.rm_rf(output)
        raise RPEFT::Error, 'the best one so far is at /elsewhere'
      end
      super(config, **options, &block)
    end
    _status, _out, err = search('--learning-rate', '1e-4,2e-4')

    assert_equal "rpeft: the best one so far is at /elsewhere\n", err
  end

  private

  def respond_with(outcomes, **options)
    RPEFT.backend = @backend = SearchBackend.new(outcomes, **options)
  end

  def search(*arguments)
    run_cli(['lora', 'search', '--model', 'fake/model', '--dataset', @dataset, '--eval-split', '0.5', '--output', @output, *arguments])
  end

  def payloads
    @backend.calls.filter_map { |name, config| config if name == :train_lora }
  end

  def assert_usage_error(message, *arguments)
    status, _out, err = search(*arguments)

    assert_equal 2, status, arguments.inspect
    assert_equal "rpeft: #{message}", err.lines.first.strip[0, message.size + 7], arguments.inspect
    assert_includes err, 'Usage: rpeft lora search'
    assert_empty payloads
  end
end
