# frozen_string_literal: true

require 'test_helper'

class TestCLILoRATrain < RPEFTTest
  def setup
    super
    @workdir = Dir.mktmpdir('rpeft_test')
    @dataset = File.join(@workdir, 'train.jsonl')
    File.write(@dataset, %({"text":"User: hi\\nAssistant: hello"}\n))
  end

  def teardown
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_requires_model_dataset_and_output
    status, _out, err = run_cli(%w(lora train))

    assert_equal 2, status
    assert_includes err, '--model'
    assert_includes err, '--dataset'
    assert_includes err, '--output'
    assert_empty @backend.calls
  end

  # The options come from what it shares with `rpeft lora search`.
  def test_help_lists_every_option_as_a_single_value
    _status, out, = run_cli(%w(lora train --help))

    assert_equal %w(model adapter dataset eval-dataset eval-split early-stopping-patience output rank alpha dropout target-modules epochs batch-size gradient-accumulation-steps gradient-checkpointing learning-rate seed max-length train-on-prompt quantization provenance device dry-run help), out.scan(/^ +(?:-h, )?--(?:\[no-\])?([\w-]+)/).flatten
    refute_includes out, '[,'
  end

  def test_help_lists_every_dataset_format
    status, out, = run_cli(%w(lora train --help))

    assert_equal 0, status
    assert_includes out, '"text"'
    assert_includes out, '"instruction"/"output"'
    assert_includes out, '"messages"'
  end

  def test_rejects_an_invalid_option_value
    status, _out, err = run_cli(['lora', 'train', '--model', 'm', '--dataset', @dataset,
                                 '--output', File.join(@workdir, 'adapter'), '--rank', 'x'])

    assert_equal 2, status
    assert_includes err, '--rank'
  end

  def test_trains_and_reports_the_adapter_path
    output = File.join(@workdir, 'adapter')

    status, out, = run_cli(['lora', 'train', '--model', 'fake/model', '--dataset', @dataset,
                            '--output', output, '--rank', '2', '--epochs', '1',
                            '--target-modules', 'q_proj,v_proj', '--device', 'cpu'])

    assert_equal 0, status
    assert_includes out, "Adapter saved to #{output}"
    assert_includes out, 'Training loss (average): 2.5000'

    _name, config = @backend.calls.find { |call| call.first == :train_lora }
    assert_equal 'fake/model', config['base_model']
    assert_equal 2, config.dig('lora', 'r')
    assert_equal %w(q_proj v_proj), config.dig('lora', 'target_modules')
    assert_equal 1, config['epochs']
    assert_equal 'cpu', config['device']
    refute config['train_on_prompt']
  end

  def test_trains_an_adapter_further
    write_adapter
    status, out, = run_cli(['lora', 'train', '--adapter', @adapter, '--dataset', @dataset, '--output', File.join(@workdir, 'further'), '--epochs', '1'])

    assert_equal 0, status
    assert_equal [@adapter, 'fake/base', 1], @backend.calls.last.last.values_at('adapter_path', 'base_model', 'epochs')
    assert_includes out, "Adapter saved to #{File.join(@workdir, 'further')}"

    run_cli(['lora', 'train', '--adapter', @adapter, '--model', 'other/base', '--dataset', @dataset, '--output', File.join(@workdir, 'further')])

    assert_equal 'other/base', @backend.calls.last.last['base_model']
  end

  def test_an_adapter_trained_further_keeps_its_settings
    write_adapter
    [%w(--rank 4), %w(--alpha 4), %w(--dropout 0.1), %w(--target-modules q_proj), %w(--quantization nf4)].each do |option|
      status, _out, err = run_cli(['lora', 'train', '--adapter', @adapter, '--dataset', @dataset, '--output', File.join(@workdir, 'further'), *option])

      refute_equal 0, status
      assert_includes err, "#{option.first} cannot be combined with --adapter"
    end
    assert_empty @backend.calls
  end

  def test_dry_run_checks_the_dataset_against_the_adapter
    write_adapter
    options = ['lora', 'train', '--adapter', @adapter, '--dataset', @dataset, '--dry-run']
    status, = run_cli(options)

    assert_equal 0, status
    assert_equal 'fake/base', @backend.calls.last.last['model']

    write_adapter('dataset_format' => 'messages')
    status, out, = run_cli(options)

    assert_equal 1, status
    assert_match(/^Adapter:   the adapter was trained on messages records, so it cannot go on with/, out)
  end

  def test_seed_reaches_the_backend
    options = ['lora', 'train', '--model', 'fake/model', '--dataset', @dataset, '--output', File.join(@workdir, 'adapter'), '--seed']
    status, = run_cli([*options, '7'])

    assert_equal 0, status
    assert_equal 7, @backend.calls.last.last['seed']

    status, _out, err = run_cli([*options, '-1'])

    refute_equal 0, status
    assert_match(/\Arpeft: seed must be an Integer/, err)
  end

  def test_shows_control_characters_in_the_name_of_the_output_directory
    status, out, = run_cli(
      ['lora', 'train', '--model', 'fake/model', '--dataset', @dataset, '--output', File.join(@workdir, "a\e[2J"), '--device', 'cpu']
    )

    assert_equal 0, status
    assert_includes out, "Adapter saved to #{@workdir}/a\\x1B[2J\n"
  end

  def test_memory_options_are_passed_on
    arguments = ['lora', 'train', '--model', 'fake/model', '--dataset', @dataset, '--output', File.join(@workdir, 'adapter'), '--device', 'cpu']

    [[[], [nil, nil]], [%w(--gradient-accumulation-steps 4 --gradient-checkpointing), [4, true]], [%w(--no-gradient-checkpointing), [nil, false]]].each do |options, expected|
      status, = run_cli([*arguments, *options])

      assert_equal 0, status
      config = @backend.calls.last.last
      assert_equal expected, [options.include?('--gradient-accumulation-steps') ? config['gradient_accumulation_steps'] : nil, config['gradient_checkpointing']]
    end
    status, _out, err = run_cli([*arguments, '--gradient-accumulation-steps', 'x'])

    assert_equal 2, status
    assert_includes err, '--gradient-accumulation-steps'
  end

  def test_train_on_prompt_flag_trains_on_the_prompts_too
    status, = run_cli(['lora', 'train', '--model', 'fake/model', '--dataset', @dataset,
                       '--output', File.join(@workdir, 'adapter'), '--device', 'cpu', '--train-on-prompt'])

    assert_equal 0, status

    _name, config = @backend.calls.find { |call| call.first == :train_lora }
    assert config['train_on_prompt']
  end

  def test_target_modules_takes_all_linear_alone
    arguments = ['lora', 'train', '--model', 'fake/model', '--dataset', @dataset, '--output', File.join(@workdir, 'adapter'), '--device', 'cpu']

    status, = run_cli([*arguments, '--target-modules', 'all-linear'])

    assert_equal 0, status
    assert_equal 'all-linear', @backend.calls.last.last.dig('lora', 'target_modules')

    {[] => 'all-linear', %w(--target-modules ALL-LINEAR) => 'all-linear', %w(--target-modules peft-defaults) => nil, %w(--target-modules Peft-Defaults) => nil,
     %w(--target-modules q_proj) => %w(q_proj), %w(--target-modules q_proj,v_proj) => %w(q_proj v_proj)}.each do |options, expected|
      run_cli([*arguments, *options])

      assert_equal [expected], [@backend.calls.last.last['lora'].fetch('target_modules')], options.inspect
    end

    status, _out, err = run_cli([*arguments, '--target-modules', 'q_proj,peft-defaults'])

    assert_equal 2, status
    assert_includes err, 'peft-defaults goes alone'

    status, _out, err = run_cli([*arguments, '--target-modules', 'all-linear,q_proj'])

    assert_equal 1, status
    assert_match(/takes 'all-linear' alone/, err)
  end

  def test_quantization_flag_loads_the_base_model_quantized
    status, = run_cli(['lora', 'train', '--model', 'fake/model', '--dataset', @dataset,
                       '--output', File.join(@workdir, 'adapter'), '--device', 'cpu', '--quantization', 'nf4'])

    assert_equal 0, status

    _name, config = @backend.calls.find { |call| call.first == :train_lora }
    assert_equal 'nf4', config['quantization']
  end

  def test_quantization_flag_rejects_an_unknown_type
    status, _out, err = run_cli(['lora', 'train', '--model', 'fake/model', '--dataset', @dataset,
                                 '--output', File.join(@workdir, 'adapter'), '--quantization', 'int8'])

    assert_equal 2, status
    assert_match(/quantization/, err)
    assert_empty @backend.calls
  end

  def test_dry_run_checks_the_dataset_and_trains_nothing
    status, out, = run_cli(['lora', 'train', '--dry-run', '--model', 'fake/model', '--dataset', @dataset,
                            '--max-length', '64', '--train-on-prompt'])

    assert_equal 0, status
    assert_equal <<~OUT, out
      Format:    text, 1 example
      Tokens:    min 10, median 20, max 30 (max_length 64)
      Skipped:   none
      Warnings:  none
      Errors:    none
    OUT
    assert_equal([:check_dataset], @backend.calls.map(&:first))
    assert_equal [64, true], @backend.calls.first.last.values_at('max_length', 'train_on_prompt')
  end

  def test_dry_run_lists_what_would_stop_training_and_exits_with_one
    RPEFT.backend = FakeBackend.new(responses: {check_dataset: {
                                      'records' => 3, 'kept' => 1, 'tokens' => nil, 'error_count' => 1, 'skipped_count' => 1,
                                      'errors' => [{'line' => 1, 'record' => 1, 'kind' => 'unreadable', 'message' => "could not\nbe \e[2Jread"}],
                                      'skipped' => [{'line' => 2, 'record' => 2}]
                                    }})
    File.write(@dataset, "{\"text\":\"a\"}\n" * 3)

    status, out, = run_cli(['lora', 'train', '--dry-run', '--model', 'fake/model', '--dataset', @dataset])

    assert_equal 1, status
    assert_equal <<~'OUT', out
      Format:    text, 3 examples
      Skipped:   1 example with no answer left within max_length: line 2
      Warnings:  none
      Errors:    1 error that would stop training: line 1
        line 1: could not\nbe \x1B[2Jread
    OUT
  end

  def test_dry_run_reports_a_dataset_without_a_format_or_an_example_to_train_on
    File.write(@dataset, "not json\n")

    status, out, = run_cli(['lora', 'train', '--dry-run', '--model', 'fake/model', '--dataset', @dataset])

    assert_equal 1, status
    assert_equal <<~OUT, out
      Format:    unknown
      Skipped:   none
      Warnings:  none
      Errors:    1 error that would stop training: line 1
        line 1: is not valid JSON, so the format cannot be told
    OUT
    assert_empty @backend.calls

    RPEFT.backend = FakeBackend.new(responses: {check_dataset: {
                                      'records' => 1, 'kept' => 0, 'tokens' => {'min' => 40, 'median' => 40, 'max' => 40},
                                      'errors' => [], 'error_count' => 0, 'skipped' => [{'line' => 1, 'record' => 1}], 'skipped_count' => 1
                                    }})
    File.write(@dataset, %({"text":"a"}\n))

    status, out, = run_cli(['lora', 'train', '--dry-run', '--model', 'fake/model', '--dataset', @dataset])

    assert_equal 1, status
    assert_includes out, "Errors:    1 error that would stop training\n  has no example left to train on: every one is skipped\n"
  end

  def test_prints_the_validation_loss_and_which_epoch_was_kept
    output = File.join(@workdir, 'adapter')
    arguments = ['lora', 'train', '--model', 'fake/model', '--dataset', @dataset, '--eval-dataset', @dataset, '--output', output, '--epochs', '10', '--device', 'cpu']

    _status, out, = run_cli(arguments)

    assert_equal 'Validation loss: 2.7500', out.lines.last.chomp

    status, out, = run_cli([*arguments, '--early-stopping-patience', '2'])

    assert_equal 0, status
    assert_equal 'Validation loss: 2.7500 (epoch 1 of 10, the lowest)', out.lines.last.chomp
    assert_equal [@dataset, 2], @backend.calls.last.last.values_at('eval_dataset_path', 'early_stopping_patience')

    stopped = FakeBackend.new
    stopped.define_singleton_method(:train_lora) do |config, &block|
      super(config, &block).merge('best_epoch' => 4, 'completed_epochs' => 6, 'stopped_early' => true)
    end
    RPEFT.backend = stopped
    _status, out, = run_cli([*arguments, '--early-stopping-patience', '2'])

    assert_equal 'Validation loss: 2.7500 (epoch 4, the lowest; stopped early after epoch 6 of 10)', out.lines.last.chomp
  end

  def test_early_stopping_patience_is_a_usage_error_without_an_eval_dataset
    status, _out, err = run_cli(
      ['lora', 'train', '--model', 'fake/model', '--dataset', @dataset, '--output', File.join(@workdir, 'adapter'), '--early-stopping-patience', '2']
    )

    assert_equal 2, status
    assert_equal 'rpeft: --early-stopping-patience requires --eval-dataset or --eval-split', err.lines.first.chomp
    assert_empty @backend.calls
  end

  def test_eval_split_stands_in_for_an_eval_dataset
    arguments = ['lora', 'train', '--model', 'fake/model', '--dataset', @dataset, '--output', File.join(@workdir, 'adapter'), '--device', 'cpu', '--eval-split', '0.1']

    status, out, = run_cli([*arguments, '--early-stopping-patience', '2'])

    assert_equal 0, status
    assert_includes out, 'Validation loss: 2.7500 (epoch 1 of 3, the lowest)'
    assert_equal [nil, 0.1, 2], @backend.calls.last.last.values_at('eval_dataset_path', 'eval_split', 'early_stopping_patience')

    status, _out, err = run_cli([*arguments, '--eval-dataset', @dataset])

    assert_equal 2, status
    assert_equal 'rpeft: --eval-split cannot be combined with --eval-dataset', err.lines.first.chomp
  end

  def test_dry_run_tells_how_the_dataset_would_be_split
    arguments = ['lora', 'train', '--dry-run', '--model', 'fake/model', '--dataset', @dataset, '--eval-split']
    # Three records, of which the examples kept are split.
    {
      [3, '0.5'] => [0, '2 held out, which leaves 1 example to train on'], [2, '0.5'] => [0, '1 held out, which leaves 1 example to train on'],
      [3, '0.9'] => [1, '3 held out, which leaves none to train on'], [1, '0.1'] => [1, '1 held out, which leaves none to train on']
    }.each do |(kept, share), (expected, split)|
      RPEFT.backend = FakeBackend.new(responses: {check_dataset: {
                                        'records' => 3, 'kept' => kept, 'tokens' => nil, 'error_count' => 0, 'skipped_count' => 3 - kept, 'errors' => [],
                                        'skipped' => Array.new(3 - kept) { |index| {'line' => index + 1, 'record' => index + 1} }
                                      }})
      status, out, = run_cli([*arguments, share])

      assert_equal [expected, "Split:     #{split}"], [status, out.lines.last.chomp]
    end
    RPEFT.backend = @backend
    status, _out, err = run_cli([*arguments, '1.5'])

    assert_equal 1, status
    assert_match(/eval_split must be a Float between/, err)
    assert_empty @backend.calls
  end

  def test_dry_run_checks_the_eval_dataset_too
    validation = File.join(@workdir, 'validation.jsonl')
    File.write(validation, %({"instruction":"Say hi","output":"hi"}\n))

    status, out, = dry_run(@dataset, validation)

    assert_equal 0, status
    assert_equal ["Dataset:   #{@dataset}", "Dataset:   #{validation}", 'Formats:   can be used together'], out.lines(chomp: true).grep(/\A(Dataset|Formats):/)
    assert_equal(2, @backend.calls.count { |name, _| name == :check_dataset })
  end

  def test_dry_run_tells_formats_that_training_would_refuse_together
    validation = File.join(@workdir, 'validation.jsonl')
    File.write(validation, %({"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]}\n))

    status, out, = dry_run(@dataset, validation)

    assert_equal 1, status
    assert_equal 'Formats:   cannot be used together', out.lines.last.chomp
  end

  def test_dry_run_lists_warnings_and_still_exits_with_zero
    listed = [{'line' => 30, 'record' => 30, 'kind' => 'conflict', 'other' => {'line' => 1, 'record' => 1}}] +
             Array.new(20) { |index| {'line' => index + 2, 'record' => index + 2, 'kind' => 'duplicate', 'other' => {'line' => 1, 'record' => 1}} }
    RPEFT.backend = FakeBackend.new(responses: {check_dataset: {
                                      'records' => 23, 'kept' => 23, 'tokens' => nil, 'errors' => [], 'error_count' => 0, 'skipped' => [], 'skipped_count' => 0,
                                      'warnings' => listed, 'warning_counts' => {'leak' => 0, 'conflict' => 1, 'duplicate' => 22}
                                    }})

    status, out, = run_cli(['lora', 'train', '--dry-run', '--model', 'fake/model', '--dataset', @dataset])

    assert_equal 0, status
    assert_includes out, "Warnings:  1 conflicting, 22 repeated, which training would not stop at\n  line 30: has the same prompt as line 1 and another answer\n  line 2: is the same example as line 1\n"
    assert_includes out, "  line 21: is the same example as line 1\n  and 2 more repeated\nErrors:    none\n"
  end

  def test_dry_run_compares_the_dataset_with_the_eval_dataset
    validation = File.join(@workdir, 'validation.jsonl')
    File.write(validation, %({"text":"other"}\n))
    dry_run(@dataset, validation)
    evaluation, training = @backend.calls.map(&:last)

    assert_equal [validation, nil], evaluation.values_at('dataset_path', 'eval_dataset_path')
    assert_equal [@dataset, validation], training.values_at('dataset_path', 'eval_dataset_path')
  end

  def test_dry_run_checks_the_dataset_alone_beside_an_eval_dataset_without_a_format
    validation = File.join(@workdir, 'validation.jsonl')
    File.write(validation, "not json\n")

    status, out, err = dry_run(@dataset, validation)

    assert_equal [1, ''], [status, err]
    assert_equal ["Dataset:   #{@dataset}", 'Format:    text, 1 example', "Dataset:   #{validation}", 'Format:    unknown'], out.lines(chomp: true).grep(/\A(Dataset|Format):/)
    assert_nil @backend.calls.last.last['eval_dataset_path']
  end

  def test_dry_run_goes_on_past_a_file_it_cannot_read_and_keeps_its_name_on_one_line
    forged = File.join(@workdir, "a\nErrors:    none\r\e[2J.jsonl")
    shown = "#{@workdir}/a\\nErrors:    none\\x0D\\x1B[2J.jsonl"

    {"dataset file not found: #{shown}" => nil, "dataset file cannot be read: #{shown} (Permission denied)" => 0o000}.each do |message, mode|
      next if mode && Process.uid.zero?

      if mode
        File.write(forged, %({"text":"hi"}\n))
        File.chmod(mode, forged)
      end
      [[forged, @dataset], [@dataset, forged]].each do |paths|
        RPEFT.backend = @backend = FakeBackend.new
        status, out, err = dry_run(*paths)

        assert_equal 1, status
        assert_equal "rpeft: #{message}\n", err
        assert_includes out.lines(chomp: true), "Dataset:   #{shown}"
        assert_equal(1, out.lines.count { |line| line.start_with?('Errors:') })
        assert_equal([:check_dataset], @backend.calls.map(&:first))
      end
    end
  end

  def test_dry_run_ends_at_a_model_that_cannot_be_loaded
    attempts = 0
    RPEFT.backend.define_singleton_method(:check_dataset) do |_config|
      attempts += 1
      raise RPEFT::ModelLoadError, 'no such model'
    end

    status, _out, err = dry_run(@dataset, @dataset)

    assert_equal [1, 1, "rpeft: no such model\n"], [status, attempts, err]
  end

  def test_dry_run_needs_no_output_directory_but_a_model_and_a_dataset
    status, _out, err = run_cli(%w(lora train --dry-run))

    assert_equal 2, status
    assert_equal 'rpeft: missing required option(s): --model, --dataset', err.lines.first.chomp
  end

  def test_reports_backend_errors_with_exit_status_one
    RPEFT.backend = FakeBackend.new(error: RPEFT::TrainingError.new('loss exploded'))

    status, _out, err = run_cli(['lora', 'train', '--model', 'm', '--dataset', @dataset,
                                 '--output', File.join(@workdir, 'adapter')])

    assert_equal 1, status
    assert_includes err, 'loss exploded'
  end

  private

  def write_adapter(training = {})
    @adapter = File.join(@workdir, 'trained')
    FileUtils.mkdir_p(@adapter)
    File.write(File.join(@adapter, 'adapter_config.json'), JSON.generate('peft_type' => 'LORA', 'r' => 4, 'lora_alpha' => 8, 'lora_dropout' => 0.1, 'target_modules' => %w(q_proj)))
    File.write(File.join(@adapter, 'rpeft_metadata.json'), JSON.generate('base_model' => 'fake/base', 'training' => training))
  end

  def dry_run(dataset, eval_dataset)
    run_cli(['lora', 'train', '--dry-run', '--model', 'fake/model', '--dataset', dataset, '--eval-dataset', eval_dataset])
  end
end
