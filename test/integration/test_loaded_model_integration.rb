# frozen_string_literal: true

require 'test_helper'
require 'open3'
require 'rbconfig'

# Keeps tiny models loaded for real, on CPU; see test_lora_integration.rb for what the environment needs.
class TestLoadedModelIntegration < Minitest::Test
  include FourBitModel

  TINY_QWEN2 = 'trl-internal-testing/tiny-Qwen2ForCausalLM-2.5'
  PROMPT = 'Ruby is'
  CHAT = [{role: 'user', content: 'What is Ruby?'}].freeze

  def setup
    skip('set RPEFT_INTEGRATION=1 to run integration tests') unless ENV['RPEFT_INTEGRATION'] == '1'

    RPEFT.backend = nil
    @workdir = Dir.mktmpdir('rpeft_integration')
  end

  def teardown
    RPEFT.backend = nil
    FileUtils.remove_entry(@workdir) if @workdir
  end

  def test_one_loading_answers_as_generate_and_chat_do
    model = RPEFT::Model.new(path: TINY_QWEN2)
    sampled = {max_new_tokens: 6, temperature: 0.8, top_p: 0.9, seed: 7}
    expected = [
      model.generate(PROMPT, max_new_tokens: 6, device: :cpu), model.chat(CHAT, max_new_tokens: 6, device: :cpu),
      model.generate(PROMPT, **sampled, device: :cpu), model.chat(CHAT, **sampled, device: :cpu)
    ]

    answers = nil
    loads = count_loads {
      answers = model.open(device: :cpu) { |loaded|
        [
          loaded.generate(PROMPT, max_new_tokens: 6), loaded.chat(CHAT, max_new_tokens: 6),
          loaded.generate(PROMPT, **sampled), loaded.chat(CHAT, **sampled)
        ]
      }
    }

    assert_equal expected, answers
    assert_equal 1, loads
    assert_equal 0, registered
  end

  def test_a_prompt_after_a_chat_stops_on_its_own_tokens
    RPEFT.check
    transformers = PyCall.import_module('transformers')
    path = File.join(@workdir, 'stops')
    tokenizer = transformers.AutoTokenizer.from_pretrained(TINY_QWEN2)
    tokenizer.eos_token = '<|endoftext|>'
    tokenizer.save_pretrained(path)
    end_of_text, end_of_turn = ['<|endoftext|>', '<|im_end|>'].map { |token| tokenizer.convert_tokens_to_ids(token) }
    model = transformers.AutoModelForCausalLM.from_pretrained(TINY_QWEN2)
    model.generation_config.eos_token_id = end_of_text
    model.save_pretrained(path)

    stops = record_stops {
      RPEFT::Model.new(path: path).open(device: :cpu) do |loaded|
        loaded.generate(PROMPT, max_new_tokens: 2)
        loaded.chat(CHAT, max_new_tokens: 2)
        loaded.generate(PROMPT, max_new_tokens: 2)
      end
    }

    assert_equal [[end_of_text], [end_of_turn, end_of_text], [end_of_text]], stops
  end

  def test_beam_search_a_generation_config_asks_for_is_followed_as_by_generate
    RPEFT.check
    transformers = PyCall.import_module('transformers')
    path = File.join(@workdir, 'beams')
    transformers.AutoTokenizer.from_pretrained(TINY_QWEN2).save_pretrained(path)
    beams = transformers.AutoModelForCausalLM.from_pretrained(TINY_QWEN2)
    beams.generation_config.num_beams = 2
    beams.save_pretrained(path)
    model = RPEFT::Model.new(path: path)

    assert_equal(model.generate(PROMPT, max_new_tokens: 6, device: :cpu), model.open(device: :cpu) { |loaded| loaded.generate(PROMPT, max_new_tokens: 6) })
  end

  def test_an_adapter_stays_on_its_base_model
    [nil, :nf4].each do |quantization|
      next if quantization && !bitsandbytes?

      adapter = train(quantization: quantization, output_dir: File.join(@workdir, "adapter-#{quantization}"))
      expected = [adapter.generate(PROMPT, max_new_tokens: 6, device: :cpu), adapter.chat(CHAT, max_new_tokens: 6, device: :cpu)]

      answers = adapter.open(device: :cpu) { |loaded| [loaded.generate(PROMPT, max_new_tokens: 6), loaded.chat(CHAT, max_new_tokens: 6)] }

      assert_equal expected, answers, quantization.inspect
    end
  end

  def test_closing_gives_the_model_back
    loaded = RPEFT::Model.new(path: TINY_QWEN2).open(device: :cpu)
    PyCall.exec('import gc, weakref; from rpeft_backend import _loaded; rpeft_test_model = weakref.ref(next(iter(_loaded._models.values()))[1])')

    assert_equal 1, registered

    # Letting the model go must not depend on the version check the other calls run.
    PyCall.exec(<<~PYTHON)
      from rpeft_backend import _versions
      rpeft_test_require = _versions.require_minimums
      def rpeft_test_refuse():
          raise RuntimeError("checked")
      _versions.require_minimums = rpeft_test_refuse
    PYTHON
    loaded.close

    assert_equal 0, registered
    assert_nil PyCall.eval('rpeft_test_model()')
  ensure
    PyCall.exec('_versions.require_minimums = rpeft_test_require')
  end

  def test_a_failing_generation_keeps_the_model_usable_and_nothing_of_the_request
    RPEFT::Model.new(path: TINY_QWEN2).open(device: :cpu) do |loaded|
      PyCall.exec(<<~PYTHON)
        import weakref
        from rpeft_backend import _loaded
        rpeft_test_model = next(iter(_loaded._models.values()))[1]
        def rpeft_test_failing_generate(input_ids, **kwargs):
            global rpeft_test_input
            rpeft_test_input = weakref.ref(input_ids)
            raise RuntimeError("out of memory, say")
        rpeft_test_model.generate = rpeft_test_failing_generate
      PYTHON

      error = assert_raises(RPEFT::GenerationError) { loaded.generate('a private prompt', max_new_tokens: 2) }

      assert_equal 'RuntimeError: out of memory, say', error.message
      assert_instance_of RPEFT::PythonError, error.cause
      assert_equal ['RuntimeError', 'RuntimeError: out of memory, say'], [error.cause.type, error.cause.message]
      assert_match(/rpeft_test_failing_generate/, Thread.new { error.cause.traceback }.value)
      refute_includes error.full_message(highlight: false) + error.cause.traceback, 'a private prompt'
      assert_nil PyCall.eval('rpeft_test_input()'), 'the input tensor is gone while the error and the model are both alive'

      PyCall.exec('del rpeft_test_model.generate')

      assert_instance_of String, loaded.generate(PROMPT, max_new_tokens: 2)
    end
  end

  def test_a_failing_open_registers_nothing_and_keeps_no_base_model
    RPEFT.check
    PyCall.exec(<<~PYTHON)
      import weakref
      from rpeft_backend import _models
      rpeft_test_load = _models.load_tokenizer_and_model
      def rpeft_test_recording_load(*args, **kwargs):
          global rpeft_test_base
          tokenizer, model = rpeft_test_load(*args, **kwargs)
          rpeft_test_base = weakref.ref(model)
          return tokenizer, model
      _models.load_tokenizer_and_model = rpeft_test_recording_load
    PYTHON
    adapter = RPEFT::LoRA::Adapter.new(path: File.join(@workdir, 'missing'), base_model: TINY_QWEN2)

    error = assert_raises(RPEFT::ModelLoadError) { adapter.open(device: :cpu) }

    assert_instance_of RPEFT::PythonError, error.cause
    assert_equal 0, registered
    assert_nil PyCall.eval('rpeft_test_base()'), 'the base model is gone while the error is alive'
  ensure
    PyCall.exec('_models.load_tokenizer_and_model = rpeft_test_load')
  end

  def test_a_process_exits_with_a_model_left_open
    out, status = run_ruby(<<~RUBY)
      loaded = RPEFT::Model.new(path: '#{TINY_QWEN2}').open(device: :cpu)
      puts loaded.generate('#{PROMPT}', max_new_tokens: 2).class
    RUBY

    assert_predicate status, :success?, out
    assert_includes out, 'String'
  end

  def test_another_thread_cannot_use_the_model
    RPEFT::Model.new(path: TINY_QWEN2).open(device: :cpu) do |loaded|
      thread = Thread.new do
        [-> { loaded.generate(PROMPT) }, -> { loaded.close }, -> { RPEFT::Model.new(path: TINY_QWEN2).open(device: :auto) }].each do |call|
          assert_raises(RPEFT::ConfigurationError) { call.call }
        end
      end
      thread.join

      refute_predicate loaded, :closed?
      assert_instance_of String, loaded.generate(PROMPT, max_new_tokens: 2)
    end
  end

  def test_a_forked_child_cannot_use_the_model_and_exits
    skip('fork is not available') unless Process.respond_to?(:fork)

    out, status = run_ruby(<<~RUBY)
      loaded = RPEFT::Model.new(path: '#{TINY_QWEN2}').open(device: :cpu)
      pid = fork do
        loaded.generate('#{PROMPT}')
      rescue RPEFT::ConfigurationError
        puts 'refused in the child'
        $stdout.flush
      end
      Process.wait(pid)
      puts "child: \#{$?.exitstatus.inspect}"
      loaded.close
    RUBY

    assert_predicate status, :success?, out
    assert_includes out, 'refused in the child'
    assert_includes out, 'child: 0'
  end

  def test_ctrl_c_during_a_generation_closes_the_model
    out, status = run_ruby(<<~RUBY)
      opened = nil
      begin
        RPEFT::Model.new(path: '#{TINY_QWEN2}').open(device: :cpu) do |loaded|
          opened = loaded
          # The signal is sent from within the generation, so it arrives while Python runs.
          PyCall.exec(<<~PYTHON)
            import os, signal, transformers
            rpeft_test_generate = transformers.Qwen2ForCausalLM.generate
            def rpeft_test_interrupted_generate(self, *args, **kwargs):
                print("interrupting", flush=True)
                os.kill(os.getpid(), signal.SIGINT)
                return rpeft_test_generate(self, *args, **kwargs)
            transformers.Qwen2ForCausalLM.generate = rpeft_test_interrupted_generate
          PYTHON
          loaded.generate('#{PROMPT}', max_new_tokens: 2)
          puts 'not interrupted'
        end
      rescue Interrupt
        registered = PyCall.import_module('rpeft_backend._loaded')._models.__len__
        puts "interrupted, closed: \#{opened.closed?}, registered: \#{registered}"
      end
    RUBY

    assert_predicate status, :success?, out
    assert_includes out, 'interrupting'
    refute_includes out, 'not interrupted'
    assert_includes out, 'interrupted, closed: true, registered: 0'
  end

  private

  def train(quantization:, output_dir:)
    dataset = [{messages: [{role: 'user', content: 'What is Ruby?'}, {role: 'assistant', content: 'A language.'}]}] * 2
    RPEFT::LoRA.train(
      model: quantization ? wide_enough_for_4_bit(TINY_QWEN2) : TINY_QWEN2, dataset: dataset, output_dir: output_dir, rank: 2, epochs: 2, batch_size: 2,
      learning_rate: 0.05, max_length: 64, device: :cpu, quantization: quantization
    )
  end

  def registered
    PyCall.import_module('rpeft_backend._loaded')._models.__len__
  end

  def bitsandbytes?
    RPEFT.check
    !PyCall.import_module('importlib.util').find_spec('bitsandbytes').nil?
  end

  def count_loads
    RPEFT.check
    PyCall.exec(<<~PYTHON)
      from rpeft_backend import _models
      rpeft_test_loads = 0
      rpeft_test_load = _models.load_tokenizer_and_model
      def rpeft_test_counting_load(*args, **kwargs):
          global rpeft_test_loads
          rpeft_test_loads += 1
          return rpeft_test_load(*args, **kwargs)
      _models.load_tokenizer_and_model = rpeft_test_counting_load
    PYTHON
    yield
    PyCall.eval('rpeft_test_loads')
  ensure
    PyCall.exec('_models.load_tokenizer_and_model = rpeft_test_load')
  end

  # The EOS ids each generation stops on, given to generate() or left to the model's generation config.
  def record_stops
    PyCall.exec(<<~PYTHON)
      import json, transformers
      rpeft_test_stops = []
      rpeft_test_generate = transformers.Qwen2ForCausalLM.generate
      def rpeft_test_recording_generate(self, *args, **kwargs):
          stops = kwargs.get("eos_token_id", self.generation_config.eos_token_id)
          rpeft_test_stops.append(stops if isinstance(stops, list) else [stops])
          return rpeft_test_generate(self, *args, **kwargs)
      transformers.Qwen2ForCausalLM.generate = rpeft_test_recording_generate
    PYTHON
    yield
    JSON.parse(PyCall.eval('json.dumps(rpeft_test_stops)'))
  ensure
    PyCall.exec('del transformers.Qwen2ForCausalLM.generate')
  end

  def run_ruby(script)
    Open3.capture2e(*ruby_command(script))
  end

  def ruby_command(script)
    path = File.join(@workdir, 'script.rb')
    File.write(path, "require 'rpeft'\n#{script}")
    [RbConfig.ruby, '-I', File.expand_path('../../lib', __dir__), path]
  end
end
