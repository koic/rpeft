# frozen_string_literal: true

require 'test_helper'

class TestCLIChat < RPEFTTest
  # A terminal a user types these lines into; a Proc is called instead of giving a line.
  class Terminal
    def initialize(*lines)
      @lines = lines
    end

    def gets
      line = @lines.shift
      line.is_a?(Proc) ? line.call : line
    end

    def tty?
      true
    end
  end

  HINT = "Type a message. /clear starts over, /exit or Ctrl-D ends.\n"

  def test_keeps_the_conversation_and_prints_the_replies_alone_to_stdout
    reply_with('one', "two\n")

    status, out, err = chat("first\n", "second\n")

    assert_equal [0, "one\ntwo\n", ''], [status, out, err]
    assert_equal [
      [user('first')],
      [user('first'), assistant('one'), user('second')]
    ], transcripts
    assert_equal %i(open_model generate_loaded generate_loaded close_model), @backend.calls.map(&:first)
    assert_equal 512, @backend.calls[1].last['max_new_tokens']
  end

  def test_clear_starts_over_after_the_system_message
    reply_with('one', 'two', 'three')

    chat("first\n", "/clear\n", "second\n", "\n", "  \n", "/unknown\n", options: ['--system', 'Be brief.'])

    system = {'role' => 'system', 'content' => 'Be brief.'}
    assert_equal [
      [system, user('first')],
      [system, user('second')],
      [system, user('second'), assistant('two'), user('/unknown')]
    ], transcripts
  end

  def test_exit_and_the_end_of_input_end_the_command
    [["/exit\n", "never\n"], []].each do |lines|
      RPEFT.backend = @backend = FakeBackend.new
      status, out, = chat(*lines)

      assert_equal [0, ''], [status, out]
      assert_equal %i(open_model close_model), @backend.calls.map(&:first)
    end
  end

  def test_a_terminal_gets_a_prompt_and_a_hint_on_stderr
    status, out, err = chat(Terminal.new("hi\n", "/clear\n"))

    assert_equal [0, "fake completion\n"], [status, out]
    assert_equal "#{HINT}> > Started over.\n> \n", err
  end

  def test_ctrl_c_during_a_reply_stops_it_and_leaves_the_exchange_out
    terminal = Terminal.new("first\n", "second\n")
    @backend.define_singleton_method(:generate_loaded) do |config, &on_text|
      record(:generate_loaded, config)
      on_text.call('par')
      raise Interrupt if @calls.size == 2

      {'completion' => 'par'}
    end

    status, out, err = chat(terminal)

    assert_equal [0, "par\npar\n"], [status, out]
    assert_includes err, "Stopped. This message and its reply are left out of the conversation.\n"
    assert_equal [[user('first')], [user('second')]], transcripts
  end

  def test_ctrl_c_at_the_prompt_or_in_a_script_ends_the_command_with_the_model_closed
    interrupted = -> { raise Interrupt }
    status, = chat(Terminal.new(interrupted))

    assert_equal 130, status
    assert_equal %i(open_model close_model), @backend.calls.map(&:first)

    RPEFT.backend = @backend = FakeBackend.new
    fail_generation_with(Interrupt.new)
    status, = chat("only\n")

    assert_equal 130, status
    assert_equal :close_model, @backend.calls.last.first
  end

  def test_a_failing_reply_is_shown_and_ends_a_script_alone
    fail_generation_with(RPEFT::GenerationError.new("the template \e[2J refuses it"))

    status, _out, err = chat(Terminal.new("first\n", "second\n"))

    assert_equal 0, status
    assert_equal 2, err.scan("rpeft: the template \\x1B[2J refuses it\n").size
    assert_equal [[user('first')], [user('second')]], transcripts

    status, _out, err = chat("first\n", "second\n")

    assert_equal [1, "rpeft: the template \\x1B[2J refuses it\n"], [status, err]
    assert_equal :close_model, @backend.calls.last.first
  end

  def test_sets_in_the_further_lines_of_an_error
    fail_generation_with(RPEFT::GenerationError.new("refused\nrpeft: done"))
    _status, _out, err = chat(Terminal.new("first\n"))

    assert_includes err, "rpeft: refused\n  rpeft: done\n"
  end

  def test_a_reply_that_fails_halfway_has_its_line_ended_before_the_next_one
    replies = [['half', RPEFT::GenerationError.new('out of memory')], ["line\n", RPEFT::GenerationError.new('again')], [nil, RPEFT::GenerationError.new('at once')], ['whole']]
    @backend.define_singleton_method(:generate_loaded) do |_config, &on_text|
      text, error = replies.shift
      on_text.call(text) if text
      raise error if error

      {'completion' => text}
    end

    _status, out, = chat(Terminal.new("1\n", "2\n", "3\n", "4\n"))

    assert_equal "half\nline\nwhole\n", out
  end

  def test_control_characters_and_invalid_input_reach_neither_the_terminal_nor_the_model
    reply_with("a\e[2J")

    _status, out, = chat("caf\xE9\r\n".b)

    assert_equal "a\\x1B[2J\n", out
    assert_equal [[user("caf\uFFFD")]], transcripts
  end

  def test_refuses_bad_options_before_loading_the_model
    [%w(--max-new-tokens 0), %w(--temperature 0), %w(--temperature 1e999), %w(--top-p 1.5), %w(--seed 18446744073709551616)].each do |option|
      status, _out, err = chat(options: option)

      assert_equal 1, status, option.inspect
      assert_match(/\Arpeft: /, err)
    end
    status, = run_cli(%w(chat))
    assert_equal 2, status
    status, = run_cli(%w(chat --adapter dir --model m --quantization nf4))
    assert_equal 2, status
    assert_empty @backend.calls
  end

  def test_passes_the_options_on
    chat("hi\n", options: %w(--max-new-tokens 8 --temperature 0.5 --top-p 0.9 --seed 3 --device cpu --quantization nf4))

    assert_equal %w(cpu nf4), @backend.calls[0].last.values_at('device', 'quantization')
    assert_equal [8, 0.5, 0.9, 3], @backend.calls[1].last.values_at('max_new_tokens', 'temperature', 'top_p', 'seed')
  end

  def test_notes_a_model_that_was_not_trained_on_chats
    Dir.mktmpdir('rpeft_test') do |dir|
      File.write(File.join(dir, 'adapter_config.json'), '{}')
      File.write(File.join(dir, 'adapter_model.safetensors'), '')
      {'instruction' => /\Arpeft: this model was trained on instruction examples, not on chats/, 'messages' => /\A\z/, nil => /\A\z/}.each do |format, note|
        metadata = {'base_model' => 'fake/base', 'lora' => {}, 'training' => format && {'dataset_format' => format}}
        File.write(File.join(dir, 'rpeft_metadata.json'), JSON.generate(metadata))

        status, _out, err = run_cli(['chat', '--adapter', dir])

        assert_equal 0, status
        assert_match note, err
      end
    end
  end

  private

  def chat(*lines, options: [])
    input = lines.first.is_a?(Terminal) ? lines.first : StringIO.new(lines.join)
    run_cli(['chat', '--model', 'fake/model', *options], input: input)
  end

  def reply_with(*replies)
    @backend.define_singleton_method(:generate_loaded) do |config, &on_text|
      record(:generate_loaded, config)
      write({'completion' => replies.shift}, &on_text)
    end
  end

  def fail_generation_with(error)
    @backend.define_singleton_method(:generate_loaded) do |config|
      record(:generate_loaded, config)
      raise error
    end
  end

  def transcripts
    @backend.calls.filter_map { |name, config| config['messages'].map { |message| message.transform_keys(&:to_s) } if name == :generate_loaded }
  end

  def user(content)
    {'role' => 'user', 'content' => content}
  end

  def assistant(content)
    {'role' => 'assistant', 'content' => content}
  end
end
