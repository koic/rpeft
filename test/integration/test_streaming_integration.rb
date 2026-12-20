# frozen_string_literal: true

require 'test_helper'
require 'open3'
require 'rbconfig'

# Streams completions of tiny models for real, on CPU; see test_lora_integration.rb for what the environment needs.
class TestStreamingIntegration < Minitest::Test
  TINY_LLAMA = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
  TINY_QWEN2 = 'trl-internal-testing/tiny-Qwen2ForCausalLM-2.5'
  IM_START = 151_644
  STOPS = [151_643, 151_645].freeze
  PROMPT = 'Ruby is'
  CHAT = [{role: 'user', content: 'What is Ruby?'}].freeze
  # Leading spaces after line breaks, text without spaces, characters written in several tokens, two of them in a row.
  TEXT = "def x\n    y .\n\n  \u65E5\u672C\u8A9E\u306E\u6587\u7AE0\u3067\u3059\u3002\u{1F600}\u{1F603} done \u{20BB7}\u91CE\u5BB6"

  def setup
    skip('set RPEFT_INTEGRATION=1 to run integration tests') unless ENV['RPEFT_INTEGRATION'] == '1'

    RPEFT.backend = nil
    RPEFT.check
    @workdir = Dir.mktmpdir('rpeft_integration')
    define_python_helpers
  end

  def teardown
    RPEFT.backend = nil
    FileUtils.remove_entry(@workdir) if @workdir
  end

  def test_the_pieces_joined_are_the_completion_a_generation_without_a_block_returns
    sampled = {temperature: 0.9, top_p: 0.95, seed: 7}
    [TINY_LLAMA, TINY_QWEN2].each do |path|
      model = RPEFT::Model.new(path: path)
      [{}, sampled].each do |options|
        options = {max_new_tokens: 24, device: :cpu, **options}
        pieces = []
        chat_pieces = []

        assert_equal model.generate(PROMPT, **options), model.generate(PROMPT, **options) { |text| pieces << text }
        assert_equal model.generate(PROMPT, **options), pieces.join
        assert_operator pieces.size, :>, 1
        refute_includes pieces, ''
        assert_equal model.chat(CHAT, **options), model.chat(CHAT, **options) { |text| chat_pieces << text }
        assert_equal model.chat(CHAT, **options), chat_pieces.join
      end
    end
  end

  def test_an_adapter_and_a_loaded_model_stream_too
    adapter = RPEFT::LoRA.train(
      model: TINY_QWEN2, dataset: [{messages: [*CHAT, {role: 'assistant', content: 'A language.'}]}] * 2, output_dir: File.join(@workdir, 'adapter'),
      rank: 2, epochs: 1, batch_size: 2, max_length: 64, device: :cpu
    )
    expected = [adapter.generate(PROMPT, max_new_tokens: 8, device: :cpu), adapter.chat(CHAT, max_new_tokens: 8, device: :cpu)]

    assert_equal(expected, joined { |block| adapter.generate(PROMPT, max_new_tokens: 8, device: :cpu, &block) } +
                           joined { |block| adapter.chat(CHAT, max_new_tokens: 8, device: :cpu, &block) })
    adapter.open(device: :cpu) do |loaded|
      assert_equal(expected, joined { |block| loaded.generate(PROMPT, max_new_tokens: 8, &block) } + joined { |block| loaded.chat(CHAT, max_new_tokens: 8, &block) })
    end
  end

  def test_text_is_given_only_once_no_later_token_can_change_it
    [TINY_LLAMA, TINY_QWEN2].each do |path|
      ids = PyCall.eval('rpeft_test_ids').call(path, TEXT).to_a

      # Cut after every token, as max_new_tokens may, within a character too.
      (1..ids.size).each do |length|
        completion, pieces = write(path, [ids.first(length)])

        assert_equal completion, pieces.join, "#{path} after #{length} tokens"
      end
      completion, pieces = write(path, [ids])

      assert_includes completion, "\u65E5\u672C\u8A9E\u306E\u6587\u7AE0\u3067\u3059\u3002\u{1F600}\u{1F603} done"
      assert_operator pieces.index { |piece| piece.include?("\u65E5") }, :<, pieces.index { |piece| piece.include?("\u3002") }, 'Japanese is not held back'
    end
  end

  def test_a_token_that_decoding_skips_does_not_end_a_run_of_byte_tokens
    ids = PyCall.eval('rpeft_test_ids').call(TINY_LLAMA, "\u{1F600}\u{1F603}").to_a
    tokenizer = PyCall.eval('rpeft_test_tokenizer').call(TINY_LLAMA)
    # A special token, and an id beyond the vocabulary, as a model with padded embeddings may write.
    [tokenizer.bos_token_id, PyCall.len(tokenizer)].each do |skipped|
      completion, pieces = write(TINY_LLAMA, [ids.flat_map { |id| [id, skipped] }])

      assert_equal "\u{1F600}\u{1F603}", completion.strip
      assert_equal completion, pieces.join
    end
  end

  def test_the_answer_returned_is_the_one_streamed_up_to_its_stop_token
    first, second = ['one two three', 'four five six seven eight'].map { |text| PyCall.eval('rpeft_test_ids').call(TINY_QWEN2, text).to_a }
    # Sequence 0 ends before sequence 1 and is padded, with a token that would show.
    padded = [*first, STOPS.last].then { |ids| ids + (second.first(1) * (second.size + 2 - ids.size)) }
    completion, pieces = write(TINY_QWEN2, [padded, second + second.first(2)], eos_token_id: STOPS.last, num_return_sequences: 2, do_sample: true)

    assert_equal ['one two three', 'one two three'], [completion, pieces.join]
  end

  def test_decoding_that_may_change_earlier_text_gives_one_piece_at_the_end
    beams = save(TINY_QWEN2, 'beams', num_beams: 2)
    lookup = save(TINY_QWEN2, 'lookup', prompt_lookup_num_tokens: 3)
    [beams, lookup].each do |path|
      model = RPEFT::Model.new(path: path)
      pieces = []
      completion = model.generate('one two one two one', max_new_tokens: 12, device: :cpu) { |text| pieces << text }

      assert_equal [model.generate('one two one two one', max_new_tokens: 12, device: :cpu)], [completion]
      assert_equal [completion], pieces
    end

    assert_equal ['a. b', ['a. b']], JSON.parse(PyCall.eval('rpeft_test_clean_up').call)
    assert_equal ['xc', ['xc']], JSON.parse(PyCall.eval('rpeft_test_rewriting').call)
  end

  def test_text_changed_after_it_was_given_fails_the_generation
    PyCall.exec(<<~PYTHON)
      from rpeft_backend import _streaming
      rpeft_test_decoder = _streaming._appending_decoder
      _streaming._appending_decoder = lambda tokenizer: lambda ids: "ab"[len(ids) % 2]
    PYTHON
    error = assert_raises(RPEFT::GenerationError) {
      RPEFT::Model.new(path: TINY_QWEN2).generate(PROMPT, max_new_tokens: 4, device: :cpu) { nil }
    }

    assert_match(/changed text that was already given/, error.message)
  ensure
    PyCall.exec('_streaming._appending_decoder = rpeft_test_decoder')
  end

  def test_an_exception_in_the_block_ends_the_generation_and_leaves_the_model_usable
    PyCall.exec(<<~PYTHON)
      import weakref
      from rpeft_backend import _streaming
      rpeft_test_pieces = _streaming.pieces
      rpeft_test_kept = []
      def rpeft_test_watched(*args):
          criterion = rpeft_test_pieces(*args)
          rpeft_test_kept.append(weakref.ref(criterion))
          return criterion
      _streaming.pieces = rpeft_test_watched
    PYTHON
    RPEFT::Model.new(path: TINY_QWEN2).open(device: :cpu) do |loaded|
      expected = loaded.generate(PROMPT, max_new_tokens: 4)
      steps = PyCall.eval('rpeft_test_count_steps').call
      error = assert_raises(ArgumentError) { loaded.generate(PROMPT, max_new_tokens: 200) { raise ArgumentError, 'from the block' } }

      assert_equal 'from the block', error.message
      assert_operator PyCall.eval('rpeft_test_steps').call(steps), :<, 10
      error = assert_raises(RPEFT::GenerationError) { loaded.generate(PROMPT, max_new_tokens: 200) { break } }
      assert_match(/was left with break or throw/, error.message)
      assert_equal expected, loaded.generate(PROMPT, max_new_tokens: 4)
      PyCall.exec('import gc; gc.collect()')
      assert(PyCall.eval('all(reference() is None for reference in rpeft_test_kept)'))
    end
  ensure
    PyCall.exec('_streaming.pieces = rpeft_test_pieces')
  end

  def test_ctrl_c_ends_a_streamed_generation_at_the_next_step
    suppressed = {suppress_tokens: STOPS}
    {
      'text' => suppressed, 'beams' => {**suppressed, num_beams: 2}, 'lookup' => {**suppressed, prompt_lookup_num_tokens: 3},
      # Nothing but a special token, which is skipped, so that there is never any text.
      'special' => {sequence_bias: [[[IM_START], 100.0]]}
    }.each do |name, config|
      path = save(TINY_QWEN2, name, **config)
      out, status = run_ruby(<<~RUBY)
        RPEFT::Model.new(path: '#{path}').open(device: :cpu) do |loaded|
          PyCall.exec(<<~PYTHON)
            import os, signal, transformers
            rpeft_test_forward = transformers.Qwen2ForCausalLM.forward
            rpeft_test_calls = 0
            def rpeft_test_interrupting(self, *args, **kwargs):
                global rpeft_test_calls
                rpeft_test_calls += 1
                if rpeft_test_calls == 5:
                    os.kill(os.getpid(), signal.SIGINT)
                return rpeft_test_forward(self, *args, **kwargs)
            transformers.Qwen2ForCausalLM.forward = rpeft_test_interrupting
          PYTHON
          begin
            loaded.generate('#{PROMPT}', max_new_tokens: 300) { nil }
            puts 'not interrupted'
          rescue Interrupt
            puts "interrupted after \#{PyCall.eval('rpeft_test_calls')} steps"
          end
          puts "usable: \#{loaded.generate('#{PROMPT}', max_new_tokens: 2).class}"
        end
      RUBY

      assert_predicate status, :success?, out
      assert_match(/interrupted after [5-9] steps/, out, name)
      assert_includes out, 'usable: String', name
    end
  end

  def test_the_chat_command_holds_a_conversation_and_ends_at_ctrl_c_in_a_script
    command = <<~RUBY
      require 'rpeft/cli'
      exit RPEFT::CLI.run(['chat', '--model', '#{TINY_QWEN2}', '--device', 'cpu', '--max-new-tokens', '6'])
    RUBY
    out, _err, status = Open3.capture3(*ruby_command(command), stdin_data: "What is Ruby?\nWho made it?\n")
    model = RPEFT::Model.new(path: TINY_QWEN2)
    first = model.chat(CHAT, max_new_tokens: 6, device: :cpu)
    second = model.chat([*CHAT, {role: 'assistant', content: first}, {role: 'user', content: 'Who made it?'}], max_new_tokens: 6, device: :cpu)

    assert_predicate status, :success?
    assert_equal escaped(first) + escaped(second), out

    out, status = Open3.capture2e(*ruby_command(<<~RUBY), stdin_data: "What is Ruby?\n")
      require 'rpeft/cli'
      RPEFT.check
      PyCall.exec(<<~PYTHON)
        import os, signal, transformers
        rpeft_test_forward = transformers.Qwen2ForCausalLM.forward
        def rpeft_test_interrupting(self, *args, **kwargs):
            os.kill(os.getpid(), signal.SIGINT)
            return rpeft_test_forward(self, *args, **kwargs)
        transformers.Qwen2ForCausalLM.forward = rpeft_test_interrupting
      PYTHON
      exit RPEFT::CLI.run(['chat', '--model', '#{TINY_QWEN2}', '--device', 'cpu', '--max-new-tokens', '300'])
    RUBY

    assert_equal 130, status.exitstatus, out
    assert_includes out, 'Interrupted'
  end

  private

  # As the command prints a text.
  def escaped(text)
    out = StringIO.new
    out.puts text.gsub(/[\x00-\x08\x0B-\x1F\x7F\u0080-\u009F]/) { |char| format('\\x%02X', char.ord) }
    out.string
  end

  def joined
    pieces = []
    yield(->(text) { pieces << text })
    [pieces.join]
  end

  # What complete returns and gives for a model that writes these rows of ids.
  def write(path, rows, **config)
    JSON.parse(PyCall.eval('rpeft_test_write').call(PyCall.eval('rpeft_test_tokenizer').call(path), rows, JSON.generate(config)))
  end

  # A copy of a tiny model with these values in its generation config.
  def save(model, name, **config)
    path = File.join(@workdir, name)
    PyCall.eval('rpeft_test_save').call(model, path, JSON.generate(config))
    path
  end

  def define_python_helpers
    PyCall.exec(<<~PYTHON)
      import json
      import torch
      import transformers
      from rpeft_backend import _generate, _models

      def rpeft_test_tokenizer(path):
          return _models.load_tokenizer(path)

      def rpeft_test_ids(path, text):
          return _models.load_tokenizer(path)(text, add_special_tokens=False)["input_ids"]

      def rpeft_test_save(source, path, config):
          transformers.AutoTokenizer.from_pretrained(source).save_pretrained(path)
          model = transformers.AutoModelForCausalLM.from_pretrained(source)
          model.generation_config.update(**json.loads(config))
          model.save_pretrained(path)

      def rpeft_test_write(tokenizer, rows, config="{}"):
          rows = [list(row) for row in rows]

          class Writer:
              generation_config = transformers.GenerationConfig(**json.loads(config))

              def generate(self, input_ids, stopping_criteria, **options):
                  input_ids = input_ids.repeat(len(rows), 1)
                  for step in zip(*rows):
                      input_ids = torch.cat([input_ids, torch.tensor([[token] for token in step])], dim=1)
                      for criterion in stopping_criteria:
                          criterion(input_ids, None)
                  return input_ids

          given = []
          prompt = {"text": "x", "add_special_tokens": False, "eos_token_ids": None}
          options = {"max_new_tokens": 1000, "do_sample": json.loads(config).get("do_sample", False)}
          answer = _generate.complete(
              tokenizer, Writer(), "cpu", prompt, options, lambda entry: given.append(json.loads(entry)["text"])
          )
          return json.dumps([answer["text"], [text for text in given if text]])

      def rpeft_test_word_tokenizer(words, decoder, **options):
          from tokenizers import Tokenizer, models, pre_tokenizers

          tokenizer = Tokenizer(models.WordLevel({word: index for index, word in enumerate(words)}, unk_token="?"))
          tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
          tokenizer.decoder = decoder
          return transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="?", **options)

      def rpeft_test_clean_up():
          from tokenizers import decoders

          words = ["?", "\u2581x", "\u2581a", "\u2581.", "\u2581'", "\u2581b"]
          tokenizer = rpeft_test_word_tokenizer(words, decoders.Metaspace(), clean_up_tokenization_spaces=True)
          return rpeft_test_write(tokenizer, [[2, 3, 5]])

      def rpeft_test_rewriting():
          from tokenizers import Regex, decoders

          decoder = decoders.Sequence([decoders.Fuse(), decoders.Replace("ab", "c")])
          return rpeft_test_write(rpeft_test_word_tokenizer(["?", "x", "a", "b"], decoder), [[1, 2, 3]])

      def rpeft_test_count_steps():
          counter = {"steps": 0, "forward": transformers.Qwen2ForCausalLM.forward}
          def counting(self, *args, **kwargs):
              counter["steps"] += 1
              return counter["forward"](self, *args, **kwargs)
          transformers.Qwen2ForCausalLM.forward = counting
          return counter

      def rpeft_test_steps(counter):
          transformers.Qwen2ForCausalLM.forward = counter["forward"]
          return counter["steps"]
    PYTHON
  end

  def run_ruby(script)
    Open3.capture2e(*ruby_command("require 'rpeft'\n#{script}"))
  end

  def ruby_command(script)
    path = File.join(@workdir, 'command.rb')
    File.write(path, script)
    [RbConfig.ruby, '-I', File.expand_path('../../lib', __dir__), path]
  end
end
