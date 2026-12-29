# frozen_string_literal: true

require 'test_helper'

class TestCLIExportOllama < RPEFTTest
  def setup
    super
    @workdir = Dir.mktmpdir('rpeft_test')
    @model_dir = File.join(@workdir, 'model')
    FileUtils.mkdir_p(@model_dir)
    File.write(File.join(@model_dir, 'config.json'), %({"model_type":"qwen2"}))
    RPEFT::Model.write_metadata(@model_dir, base_model: 'Qwen/Qwen2.5-Coder-0.5B', dataset_format: 'messages')
    @llama_cpp = File.join(@workdir, 'llama.cpp')
    FileUtils.mkdir_p(File.dirname(File.join(@llama_cpp, RPEFT::GGUF::METADATA_EDITOR)))
    File.write(File.join(@llama_cpp, 'convert_hf_to_gguf.py'), "# converter\n")
    File.write(File.join(@llama_cpp, RPEFT::GGUF::METADATA_EDITOR), "# editor\n")
    @ollama = File.join(@workdir, 'ollama')
    File.write(@ollama, "#!/bin/sh\n")
    File.chmod(0o755, @ollama)

    @commands = []
    @modelfiles = []
    RPEFT::GGUF.runner = lambda do |argv, _env|
      @commands << argv
      next ["Error: model '#{argv[2]}:latest' not found", false] if argv[1] == 'show'

      if argv[1] == 'create'
        @modelfiles << File.read(argv.last)
      else
        raise "unexpected command: #{argv.inspect}" unless argv.include?('--outfile') || argv.include?('--remove-metadata')

        File.binwrite(argv.include?('--outfile') ? argv[argv.index('--outfile') + 1] : argv.last, 'GGUF')
      end
      ['', true]
    end
  end

  def teardown
    RPEFT::GGUF.runner = nil
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_registers_the_model_and_says_how_to_run_it
    status, out, = run_export

    assert_equal 0, status
    assert_equal "Registered with Ollama as ruby-model\nChat with it: ollama run ruby-model\n", out
    assert_equal [@ollama, 'create', 'ruby-model', '-f'], @commands.last.first(4)
    assert_equal %(FROM ./model.gguf\nPARAMETER stop "<|im_end|>"\nPARAMETER temperature 0\n), @modelfiles.last
  end

  def test_says_how_to_prompt_a_model_by_the_format_it_was_trained_on
    {
      'text' => "Prompt it as in its training data: ollama run ruby-model 'PROMPT'",
      'instruction' => "Give it an instruction: ollama run ruby-model 'INSTRUCTION'"
    }.each do |dataset_format, usage|
      RPEFT::Model.write_metadata(@model_dir, base_model: 'Qwen/Qwen2.5-Coder-0.5B', dataset_format: dataset_format)

      _status, out, = run_export

      assert_includes out, usage
    end

    _status, out, = run_export('--chat-template')

    assert_includes out, 'Chat with it: ollama run ruby-model'
  end

  def test_no_chat_template_passes_prompts_through
    _status, out, = run_export('--no-chat-template')

    assert_includes out, "Prompt it as in its training data: ollama run ruby-model 'PROMPT'"
    assert_equal %(FROM ./model.gguf\nTEMPLATE """{{ .Prompt }}"""\nPARAMETER temperature 0\n), @modelfiles.last
  end

  def test_passes_the_quantize_type_and_keeps_the_files_in_an_output_dir
    output_dir = File.join(@workdir, 'ollama-files')

    run_export('--quantize', 'F16', '--output-dir', output_dir)

    assert_equal 'f16', @commands.find { |argv| argv.include?('--outfile') }.last
    assert_equal %w(Modelfile model.gguf), Dir.children(output_dir).sort
  end

  def test_requires_a_name
    status, _out, err = run_cli(['export', 'ollama', '--model', @model_dir])

    assert_equal 2, status
    assert_includes err, '--name'
    assert_empty @commands
  end

  def test_reports_an_invalid_name_with_exit_status_one
    status, _out, err = run_cli(['export', 'ollama', '--model', @model_dir, '--name', '-rm', '--ollama', @ollama])

    assert_equal 1, status
    assert_includes err, 'name must be an Ollama model name'
    assert_empty @commands
  end

  private

  def run_export(*options)
    run_cli(['export', 'ollama', '--model', @model_dir, '--name', 'ruby-model', '--llama-cpp', @llama_cpp, '--ollama', @ollama, *options])
  end
end
