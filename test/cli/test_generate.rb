# frozen_string_literal: true

require 'test_helper'

class TestCLIGenerate < RPEFTTest
  def setup
    super
    @workdir = Dir.mktmpdir('rpeft_test')
  end

  def teardown
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_generates_with_an_adapter_from_the_hub
    status, out, = run_cli(['generate', '--adapter', 'someone/ruby-lora', '--prompt', 'hi'])

    assert_equal 0, status
    assert_includes out, 'fake completion'
    assert_equal 'someone/ruby-lora', @backend.calls.first.last['repo_id']
    assert_equal 'hub/base', @backend.calls.last.last['model']
  end

  def test_requires_a_prompt
    status, _out, err = run_cli(%w(generate))

    assert_equal 2, status
    assert_includes err, '--prompt'
    assert_empty @backend.calls
  end

  def test_shows_control_characters_in_the_completion_instead_of_sending_them_to_the_terminal
    completion = "[1, 2, 3].reverse\e]52;c;ZWNobw==\a\e[2J\r\n# =>\t[3, 2, 1]\u009B"
    RPEFT.backend = FakeBackend.new(responses: {generate: {'completion' => completion}})

    status, out, = run_cli(['generate', '--model', 'fake/model', '--prompt', 'User: hi', '--device', 'cpu'])

    assert_equal 0, status
    assert_equal "[1, 2, 3].reverse\\x1B]52;c;ZWNobw==\\x07\\x1B[2J\\x0D\n# =>\t[3, 2, 1]\\x9B\n", out
  end

  def test_shows_control_characters_in_error_messages
    RPEFT.backend = FakeBackend.new(error: RPEFT::GenerationError.new("failed: \e[2Jcleared"))

    status, _out, err = run_cli(['generate', '--model', 'fake/model', '--prompt', 'User: hi', '--device', 'cpu'])

    assert_equal 1, status
    assert_equal "rpeft: failed: \\x1B[2Jcleared\n", err
  end

  def test_requires_a_model_or_an_adapter
    status, _out, err = run_cli(['generate', '--prompt', 'User: hi'])

    assert_equal 2, status
    assert_includes err, '--model or --adapter'
    assert_empty @backend.calls
  end

  def test_generates_from_an_adapter_without_merging
    adapter_dir = File.join(@workdir, 'adapter')
    FileUtils.mkdir_p(adapter_dir)
    metadata = {'kind' => 'lora_adapter', 'base_model' => 'meta/base', 'lora' => {'rank' => 8}}
    File.write(File.join(adapter_dir, 'rpeft_metadata.json'), JSON.generate(metadata))

    status, out, = run_cli(['generate', '--adapter', adapter_dir, '--prompt', 'User: hi', '--device', 'cpu'])

    assert_equal 0, status
    assert_includes out, 'fake completion'

    _name, config = @backend.calls.last

    assert_equal 'meta/base', config['model']
    assert_equal adapter_dir, config['adapter_path']
  end

  def test_prints_the_completion
    status, out, = run_cli(['generate', '--model', 'fake/model', '--prompt', 'User: hi', '--max-new-tokens', '8', '--device', 'cpu'])

    assert_equal 0, status
    assert_includes out, 'fake completion'

    name, config = @backend.calls.last

    assert_equal :generate, name
    assert_equal 'fake/model', config['model']
    assert_equal 'User: hi', config['prompt']
    assert_equal 8, config['max_new_tokens']
    assert_equal 'cpu', config['device']
  end

  def test_passes_sampling_options_through
    status, = run_cli(['generate', '--model', 'fake/model', '--prompt', 'User: hi', '--temperature', '0.7', '--top-p', '0.9', '--seed', '42'])

    assert_equal 0, status

    _name, config = @backend.calls.last

    assert_in_delta 0.7, config['temperature']
    assert_in_delta 0.9, config['top_p']
    assert_equal 42, config['seed']
  end

  def test_quantization_flag_loads_the_model_quantized
    status, = run_cli(['generate', '--model', 'fake/model', '--prompt', 'User: hi', '--device', 'cpu', '--quantization', 'nf4'])

    assert_equal 0, status

    _name, config = @backend.calls.last

    assert_equal 'nf4', config['quantization']
  end

  def test_quantization_flag_cannot_be_combined_with_an_adapter
    status, _out, err = run_cli(['generate', '--adapter', @workdir, '--prompt', 'User: hi', '--quantization', 'nf4'])

    assert_equal 2, status
    assert_includes err, '--quantization cannot be combined with --adapter'
    assert_empty @backend.calls
  end

  def test_reports_backend_errors_with_exit_status_one
    RPEFT.backend = FakeBackend.new(error: RPEFT::GenerationError.new('generation failed'))

    status, _out, err = run_cli(['generate', '--model', 'fake/model', '--prompt', 'User: hi'])

    assert_equal 1, status
    assert_includes err, 'generation failed'
  end
end
