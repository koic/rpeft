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

  def test_reports_backend_errors_with_exit_status_one
    RPEFT.backend = FakeBackend.new(error: RPEFT::TrainingError.new('loss exploded'))

    status, _out, err = run_cli(['lora', 'train', '--model', 'm', '--dataset', @dataset,
                                 '--output', File.join(@workdir, 'adapter')])

    assert_equal 1, status
    assert_includes err, 'loss exploded'
  end
end
