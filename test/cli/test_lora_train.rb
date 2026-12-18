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
    assert_includes out, 'Final training loss:'

    _name, config = @backend.calls.find { |call| call.first == :train_lora }
    assert_equal 'fake/model', config['base_model']
    assert_equal 2, config.dig('lora', 'r')
    assert_equal %w(q_proj v_proj), config.dig('lora', 'target_modules')
    assert_equal 1, config['epochs']
    assert_equal 'cpu', config['device']
    refute config['train_on_prompt']
  end

  def test_train_on_prompt_flag_trains_on_the_prompts_too
    status, = run_cli(['lora', 'train', '--model', 'fake/model', '--dataset', @dataset,
                       '--output', File.join(@workdir, 'adapter'), '--device', 'cpu', '--train-on-prompt'])

    assert_equal 0, status

    _name, config = @backend.calls.find { |call| call.first == :train_lora }
    assert config['train_on_prompt']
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
end
