# frozen_string_literal: true

require 'test_helper'

class TestOllama < RPEFTTest
  def setup
    super
    @workdir = Dir.mktmpdir('rpeft_test')
    @model_dir = File.join(@workdir, 'model')
    FileUtils.mkdir_p(@model_dir)
    File.write(File.join(@model_dir, 'config.json'), %({"model_type":"qwen2"}))

    @llama_cpp = File.join(@workdir, 'llama.cpp')
    FileUtils.mkdir_p(File.dirname(File.join(@llama_cpp, RPEFT::GGUF::METADATA_EDITOR)))
    File.write(File.join(@llama_cpp, 'convert_hf_to_gguf.py'), "# converter\n")
    File.write(File.join(@llama_cpp, RPEFT::GGUF::METADATA_EDITOR), "# editor\n")

    @ollama = File.join(@workdir, 'bin', 'ollama')
    FileUtils.mkdir_p(File.dirname(@ollama))
    File.write(@ollama, "#!/bin/sh\n")
    File.chmod(0o755, @ollama)

    @commands = []
    @modelfiles = []
    @create_succeeds = true
    @existing = []
    RPEFT::GGUF.runner = method(:fake_run)

    @env = save_env('LLAMA_CPP_DIR', 'PATH')
    ENV.delete('LLAMA_CPP_DIR')
    ENV['PATH'] = File.dirname(@ollama)
  end

  def teardown
    RPEFT::GGUF.runner = nil
    restore_env(@env)
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_registers_a_model_trained_on_text_with_prompts_passed_through
    record_dataset_format('text')

    assert_equal 'ruby-model', export

    create = @commands.last
    assert_equal [@ollama, 'create', 'ruby-model', '-f'], create.first(4)
    assert_equal %(FROM ./model.gguf\nTEMPLATE """{{ .Prompt }}"""\nPARAMETER temperature 0\n), @modelfiles.last
    # The chat template is left out of the GGUF file, or Ollama would wrap every prompt in it.
    assert(@commands.any? { |argv| argv.include?('--remove-metadata') })
    refute(@backend.calls.any? { |name, _config| name == :chat_format })
  end

  def test_puts_an_instruction_under_the_headings_it_was_trained_on
    record_dataset_format('instruction')

    export

    assert_equal %(FROM ./model.gguf\nTEMPLATE """### Instruction:\n{{ .Prompt }}\n\n### Response:\n"""\nPARAMETER temperature 0\n), @modelfiles.last
  end

  def test_keeps_the_chat_template_and_stops_on_the_end_of_a_turn_for_a_chat_model
    record_dataset_format('messages')

    export

    assert_equal %(FROM ./model.gguf\nPARAMETER stop "<|im_end|>"\nPARAMETER temperature 0\n), @modelfiles.last
    refute(@commands.any? { |argv| argv.include?('--remove-metadata') })
    assert_equal [[:chat_format, {'model' => @model_dir}]], @backend.calls
  end

  def test_instruction_template_matches_the_prompt_the_dataset_trains_on
    path = File.join(@workdir, 'instructions.jsonl')
    File.write(path, %({"instruction":"Say hi","output":"hi"}\n))
    dataset = RPEFT::Dataset.coerce(path)
    prompt = JSON.parse(File.readlines(dataset.path).first)['prompt']

    assert_equal prompt, RPEFT::Ollama::INSTRUCTION_TEMPLATE.sub('{{ .Prompt }}', 'Say hi')
  ensure
    dataset&.discard
  end

  def test_leaves_out_a_stop_token_that_would_need_escaping_in_the_modelfile
    record_dataset_format('messages')
    RPEFT.backend = FakeBackend.new(responses: {chat_format: {'chat_template' => true, 'end_of_turn' => %(<"end">)}})

    export

    assert_equal "FROM ./model.gguf\nPARAMETER temperature 0\n", @modelfiles.last
  end

  def test_refuses_a_chat_model_without_a_chat_template
    record_dataset_format('messages')
    RPEFT.backend = FakeBackend.new(responses: {chat_format: {'chat_template' => false, 'end_of_turn' => nil}})

    error = assert_raises(RPEFT::ConfigurationError) { export }

    assert_match(/has no chat template/, error.message)
    assert(@commands.all? { |argv| argv[1] == 'show' })
  end

  def test_asks_how_to_prompt_a_model_without_a_recorded_dataset_format
    error = assert_raises(RPEFT::ConfigurationError) { export }

    assert_match(/records no dataset format.*pass chat_template: true/, error.message)
    assert_empty @commands

    export(chat_template: false)

    assert_equal %(FROM ./model.gguf\nTEMPLATE """{{ .Prompt }}"""\nPARAMETER temperature 0\n), @modelfiles.last
  end

  def test_an_explicit_false_passes_prompts_through_whatever_the_recorded_dataset_format
    %w(text instruction messages).each do |dataset_format|
      record_dataset_format(dataset_format)

      export(chat_template: false)

      assert_equal %(FROM ./model.gguf\nTEMPLATE """{{ .Prompt }}"""\nPARAMETER temperature 0\n), @modelfiles.last, dataset_format
    end
  end

  def test_an_explicit_chat_template_overrides_the_recorded_dataset_format
    record_dataset_format('text')

    export(chat_template: true)

    assert_equal %(FROM ./model.gguf\nPARAMETER stop "<|im_end|>"\nPARAMETER temperature 0\n), @modelfiles.last
  end

  # The names are those Ollama 0.33.1 was seen to take and refuse in `ollama create`.
  def test_refuses_a_name_ollama_would_not_take_or_read_as_an_option
    record_dataset_format('text')

    ['-rm', 'ruby model', '', 'a:b:c', 'ruby.ns/model', "r#{'p' * 80}", "ruby-model:#{'t' * 81}", 'ruby-model:-tag', nil, :ruby].each do |name|
      assert_raises(RPEFT::ConfigurationError, name.inspect) { export(name: name) }
    end
    assert_empty @commands

    ['you/ruby-model:latest', '_ruby-model', 'localhost:11434/you/ruby-model', "r#{'p' * 79}"].each do |name|
      export(name: name)

      assert_equal name, @commands.last[2]
    end
  end

  def test_refuses_to_replace_a_model_ollama_has_unless_asked
    record_dataset_format('text')
    @existing << 'llama3.2'

    error = assert_raises(RPEFT::ConfigurationError) { export(name: 'llama3.2') }

    assert_match(/already has a model named llama3\.2; pass replace: true/, error.message)
    assert_equal [[@ollama, 'show', 'llama3.2']], @commands

    export(name: 'llama3.2', replace: true)

    assert_equal 'create', @commands.last[1]
    assert_equal [@ollama, 'show', 'llama3.2'], @commands[1]
  end

  def test_leaves_alone_a_model_that_took_the_name_during_the_conversion
    record_dataset_format('text')
    @during_conversion = -> { @existing << 'ruby-model' }

    error = assert_raises(RPEFT::ConfigurationError) { export }

    assert_match(/already has a model named ruby-model/, error.message)
    refute(@commands.any? { |argv| argv[1] == 'create' })
  end

  def test_fails_before_the_export_when_the_ollama_server_is_out_of_reach
    record_dataset_format('messages')
    @server_down = true

    [false, true].each do |replace|
      error = assert_raises(RPEFT::DependencyError) { export(replace: replace) }

      assert_match(/is the Ollama server running\?\nError: timed out waiting for server to start/, error.message)
    end
    assert_equal(%w(show show), @commands.map { |argv| argv[1] })
    assert_empty @backend.calls
  end

  def test_checks_the_export_before_asking_ollama_or_the_backend
    record_dataset_format('messages')

    assert_raises(RPEFT::ConfigurationError) do
      export(quantize: :q4)
    end
    assert_raises(RPEFT::DependencyError) do
      RPEFT::Model.new(path: @model_dir).export_to_ollama('ruby-model')
    end

    assert_empty @commands
    assert_empty @backend.calls
  end

  def test_works_next_to_the_model_and_cleans_up_when_ollama_create_fails
    record_dataset_format('text')
    @create_succeeds = false

    assert_raises(RPEFT::ExportError) do
      export
    end

    assert_equal @workdir, File.dirname(File.dirname(@commands.last.last))
    assert_equal %w(bin llama.cpp model), Dir.children(@workdir).sort
  end

  def test_reports_a_file_system_failure_as_an_export_error
    record_dataset_format('text')
    File.write(File.join(@workdir, 'file'), '')

    error = assert_raises(RPEFT::ExportError) { export(output_dir: File.join(@workdir, 'file', 'ollama')) }

    assert_match(/Ollama export of .* failed/, error.message)
  end

  def test_reads_metadata_of_another_shape_as_no_record
    ['{"dataset_format"', '["text"]', ''].each do |content|
      File.write(File.join(@model_dir, 'rpeft_metadata.json'), content)

      error = assert_raises(RPEFT::ConfigurationError) { export }

      assert_match(/records no dataset format/, error.message)
    end
  end

  def test_refuses_metadata_too_large_to_be_its_own_without_reading_it_whole
    target = File.join(@workdir, 'weights')
    File.open(target, 'w') do |file|
      file.truncate(RPEFT::Model::MAX_METADATA_BYTES + 1)
    end
    File.symlink(target, File.join(@model_dir, 'rpeft_metadata.json'))

    error = assert_raises(RPEFT::ModelLoadError) { export(chat_template: false) }

    assert_match(/too large to be RPEFT metadata/, error.message)
    assert_empty @commands
  end

  def test_reports_metadata_it_cannot_read
    record_dataset_format('text')
    File.chmod(0o000, File.join(@model_dir, 'rpeft_metadata.json'))
    skip('running as a user who reads any file') if File.readable?(File.join(@model_dir, 'rpeft_metadata.json'))

    assert_raises(RPEFT::ModelLoadError) { export }
  ensure
    File.chmod(0o644, File.join(@model_dir, 'rpeft_metadata.json'))
  end

  def test_refuses_a_chat_template_that_is_not_a_boolean
    record_dataset_format('text')

    assert_raises(RPEFT::ConfigurationError) { export(chat_template: 'yes') }
  end

  def test_needs_ollama
    record_dataset_format('text')
    ENV['PATH'] = File.join(@workdir, 'empty-bin')

    error = assert_raises(RPEFT::DependencyError) { export }

    assert_match(/ollama not found on PATH/, error.message)
    assert_empty @commands

    export(ollama: @ollama)

    assert_equal @ollama, @commands.last.first
  end

  def test_refuses_an_ollama_that_is_not_executable
    record_dataset_format('text')
    File.chmod(0o644, @ollama)

    assert_raises(RPEFT::DependencyError) { export(ollama: @ollama) }
  end

  def test_refuses_a_hub_model_id_before_reading_its_tokenizer
    [nil, true].each do |chat_template|
      error = assert_raises(RPEFT::ConfigurationError) {
        RPEFT::Model.new(path: 'Qwen/Qwen2.5-Coder-0.5B').export_to_ollama('ruby-model', chat_template: chat_template)
      }

      assert_match(/needs a local model directory/, error.message)
    end
    assert_empty @backend.calls
    assert_empty @commands
  end

  def test_removes_its_files_once_ollama_has_the_model
    record_dataset_format('text')

    export

    refute_path_exists @commands.last.last
  end

  def test_keeps_its_files_in_an_output_dir_when_asked
    record_dataset_format('text')
    output_dir = File.join(@workdir, 'ollama')

    export(output_dir: output_dir)

    assert_equal %w(Modelfile model.gguf), Dir.children(output_dir).sort
    assert_equal @modelfiles.last, File.read(File.join(output_dir, 'Modelfile'))
    assert_equal %w(bin llama.cpp model ollama), Dir.children(@workdir).sort
  end

  def test_neither_follows_nor_registers_a_link_put_in_the_output_dir_during_the_conversion
    record_dataset_format('text')
    output_dir = File.join(@workdir, 'ollama')
    victim = File.join(@workdir, 'victim')
    File.write(victim, 'precious')
    @during_conversion = -> { File.symlink(victim, File.join(output_dir, 'Modelfile')) unless File.symlink?(File.join(output_dir, 'Modelfile')) }

    error = assert_raises(RPEFT::ExportError) { export(output_dir: output_dir) }

    assert_match(/registered ruby-model with Ollama, but could not keep its files/, error.message)
    assert_equal 'precious', File.read(victim)
    assert_equal %(FROM ./model.gguf\nTEMPLATE """{{ .Prompt }}"""\nPARAMETER temperature 0\n), @modelfiles.last
  end

  def test_refuses_an_output_dir_that_is_not_empty
    record_dataset_format('text')
    output_dir = File.join(@workdir, 'ollama')
    FileUtils.mkdir_p(output_dir)
    File.write(File.join(output_dir, 'notes.txt'), 'keep me')

    assert_raises(RPEFT::ConfigurationError) do
      export(output_dir: output_dir)
    end
    assert_empty @commands
  end

  def test_reports_a_failing_ollama_create
    record_dataset_format('text')
    @create_succeeds = false

    error = assert_raises(RPEFT::ExportError) { export }

    assert_match(/ollama create failed:\nError: invalid model name/, error.message)
  end

  def test_an_interrupt_is_raised_even_when_cleaning_up_after_it_fails
    record_dataset_format('text')
    @during_conversion = -> { raise Interrupt }

    FileUtils.stub(:remove_entry, ->(*) { raise Errno::EACCES }) do
      assert_raises(Interrupt) { export }
    end
  end

  private

  def export(name: 'ruby-model', **options)
    RPEFT::Model.new(path: @model_dir).export_to_ollama(name, llama_cpp: @llama_cpp, **options)
  end

  def record_dataset_format(format)
    RPEFT::Model.write_metadata(@model_dir, base_model: 'Qwen/Qwen2.5-Coder-0.5B', dataset_format: format)
  end

  def fake_run(argv, _env)
    @commands << argv
    if argv[1] == 'show'
      return ['Error: timed out waiting for server to start', false] if @server_down
      return ['', true] if @existing.include?(argv[2])

      return ["Error: model '#{argv[2]}:latest' not found", false]
    end

    if argv[1] == 'create'
      @modelfiles << File.read(argv.last)
      return ['Error: invalid model name', false] unless @create_succeeds
    else
      File.binwrite(gguf_output(argv), "GGUF\x03\x00\x00\x00")
      @during_conversion&.call
    end
    ['', true]
  end

  # A command it does not know fails the test, rather than having its last argument written as a file.
  def gguf_output(argv)
    return argv[argv.index('--outfile') + 1] if argv.include?('--outfile')
    return argv.last if argv.include?('--remove-metadata')

    raise "unexpected command: #{argv.inspect}"
  end
end
