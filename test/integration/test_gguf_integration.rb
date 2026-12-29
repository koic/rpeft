# frozen_string_literal: true

require 'test_helper'
require 'net/http'
require 'open3'
require 'securerandom'

# Exports a merged tiny model to GGUF with a real llama.cpp checkout. Needs what the LoRA integration tests
# need, plus LLAMA_CPP_DIR pointing at a llama.cpp checkout and the converter's own dependencies, such as
# sentencepiece, installed in the same Python environment:
#
#   RPEFT_INTEGRATION=1 LLAMA_CPP_DIR=~/src/llama.cpp bundle exec rake test:integration
class TestGGUFIntegration < Minitest::Test
  # A Qwen2 model like the README's example, so the test takes the converter's Qwen2 path. The tiny Llama model
  # the LoRA tests use cannot be converted: its config sets pad_token_id to -1, which the converter rejects.
  TINY_MODEL = 'trl-internal-testing/tiny-Qwen2ForCausalLM-2.5'

  def setup
    skip('set RPEFT_INTEGRATION=1 to run integration tests') unless ENV['RPEFT_INTEGRATION'] == '1'
    skip('set LLAMA_CPP_DIR to a llama.cpp checkout to run the GGUF export test') if ENV.fetch('LLAMA_CPP_DIR', '').empty?

    RPEFT.backend = nil
    @workdir = Dir.mktmpdir('rpeft_integration')
  end

  def teardown
    RPEFT.backend = nil
    FileUtils.remove_entry(@workdir) if @workdir
  end

  def test_exports_a_merged_model_to_gguf_with_or_without_its_chat_template
    model = merged_model

    with_template = File.binread(model.export_gguf(File.join(@workdir, 'model.gguf')))
    without_template = File.binread(model.export_gguf(File.join(@workdir, 'model-plain.gguf'), chat_template: false))

    assert_equal 'GGUF', with_template[0, 4]
    assert_includes with_template, RPEFT::GGUF::CHAT_TEMPLATE_KEY
    assert_equal 'GGUF', without_template[0, 4]
    refute_includes without_template, RPEFT::GGUF::CHAT_TEMPLATE_KEY
  end

  QUESTION = 'What is Ruby?'

  # Registers a model of each dataset format with a real Ollama, which CI does not have, and compares the prompt Ollama
  # hands the model with the one it was trained on. _debug_render_only is Ollama's own, undocumented way to ask for it.
  def test_ollama_prompts_a_model_as_it_was_trained
    skip('install Ollama to run the Ollama export test') unless RPEFT::Ollama.tools['ollama']

    base = loadable_model
    text = merged_model('text', [{text: "User: #{QUESTION}\nAssistant: A language."}], base: base)
    registered(text) do |name|
      prompt = "User: #{QUESTION}\nAssistant:"

      assert_equal prompt, rendered('/api/generate', model: name, prompt: prompt)
    end

    instruction = merged_model('instruction', [{instruction: QUESTION, output: 'A language.'}], base: base)
    registered(instruction) do |name|
      [[nil, QUESTION], ['a gem', "#{QUESTION}\n\n### Input:\na gem"]].each do |input, prompt|
        assert_equal trained_instruction(input), rendered('/api/generate', model: name, prompt: prompt)
      end
    end

    messages = [{role: 'user', content: QUESTION}]
    chat = merged_model('messages', [{messages: [*messages, {role: 'assistant', content: 'A language.'}]}], base: base)
    registered(instruction, chat_template: false) do |name|
      assert_equal trained_instruction(nil), rendered('/api/generate', model: name, prompt: trained_instruction(nil))
    end

    registered(chat) do |name, modelfile|
      assert_includes modelfile, 'PARAMETER stop <|im_end|>'
      assert_equal trained_chat(chat, messages), rendered('/api/chat', model: name, messages: messages)
    end
  end

  # Its weights are random, so sampling would hardly write the same twenty tokens twice.
  def test_ollama_gives_the_same_question_the_same_answer
    skip('install Ollama to run the Ollama export test') unless RPEFT::Ollama.tools['ollama']

    model = merged_model('instruction', [{instruction: QUESTION, output: 'A language.'}], base: loadable_model)
    registered(model) do |name, modelfile|
      assert_includes modelfile, 'PARAMETER temperature 0'
      answers = Array.new(3) { ask('/api/generate', model: name, prompt: QUESTION, options: {num_predict: 20}).fetch('response') }
      sampled = Array.new(3) { ask('/api/generate', model: name, prompt: QUESTION, options: {num_predict: 20, temperature: 0.8}).fetch('response') }

      refute_empty answers.first
      assert_equal 1, answers.uniq.size
      assert_operator sampled.uniq.size, :>, 1, 'a request can still ask for varied answers'
    end
  end

  # Answers are compared with those of the same requests made here, since Transformers may take the other of two nearly
  # equal tokens.
  def test_evaluates_a_model_as_ollama_answers
    skip('install Ollama to run the Ollama export test') unless RPEFT::Ollama.tools['ollama']

    base = loadable_model
    messages = [{role: 'system', content: 'Be brief.'}, {role: 'user', content: QUESTION}]
    chats = [{messages: [*messages, {role: 'assistant', content: 'A language.'}]}]
    instructions = [{instruction: QUESTION, output: 'A language.'}, {instruction: QUESTION, input: 'a gem', output: 'A library.'}]
    instruction = merged_model('instruction', instructions, base: base)

    registered(instruction) do |name|
      evaluation = evaluated(name, instructions, '/api/generate', [{prompt: QUESTION}, {prompt: "#{QUESTION}\n\n### Input:\na gem"}])

      refute_predicate evaluation, :sampled?
      assert_equal trained_instruction('a gem'), rendered('/api/generate', model: name, prompt: evaluation.examples.last.prompt)
      assert_raises(RPEFT::ConfigurationError) do
        RPEFT::Ollama.evaluate(name, chats)
      end
      assert_raises(RPEFT::GenerationError) { RPEFT::Ollama.evaluate(name, [{instruction: 'a b c ' * 50_000, output: 'a'}]) }
    end
    registered(instruction, chat_template: false) do |name|
      evaluated(name, instructions, '/api/generate', [{prompt: trained_instruction(nil)}, {prompt: trained_instruction('a gem')}])
    end
    registered(merged_model('messages', chats, base: base)) do |name|
      evaluated(name, chats, '/api/chat', [{messages: messages}])
      assert_raises(RPEFT::ConfigurationError) { RPEFT::Ollama.evaluate(name, instructions) }
    end
  end

  private

  def evaluated(name, records, path, questions)
    evaluation = RPEFT::Ollama.evaluate(name, records, max_new_tokens: 20)
    asked = questions.map { |question|
      body = ask(path, model: name, **question, options: {num_predict: 20})
      [body['response'] || body.dig('message', 'content'), body['eval_count'], body['done_reason'] == 'length']
    }

    assert_equal(asked, evaluation.examples.map { |example| [example.answer.text, example.answer.new_tokens, example.answer.cut_off?] })
    evaluation
  end

  def merged_model(name = 'text', records = [{text: 'Ruby is fun.'}, {text: 'Gems are libraries.'}], base: TINY_MODEL)
    adapter = RPEFT::LoRA.train(
      model: base, dataset: records, output_dir: File.join(@workdir, "#{name}-adapter"),
      rank: 2, epochs: 1, batch_size: 2, max_length: 64, device: :cpu
    )
    adapter.merge(output_dir: File.join(@workdir, "#{name}-merged"))
  end

  # The tiny model converts, but its attention heads are of a size llama.cpp refuses to load. This one, with random
  # weights and the same tokenizer, runs.
  def loadable_model
    RPEFT.check
    transformers = PyCall.import_module('transformers')
    path = File.join(@workdir, 'base')
    tokenizer = transformers.AutoTokenizer.from_pretrained(TINY_MODEL)
    tokenizer.save_pretrained(path)
    config = transformers.AutoConfig.from_pretrained(TINY_MODEL).to_dict
    config = transformers.Qwen2Config.new(
      vocab_size: config['vocab_size'], hidden_size: 64, intermediate_size: 64, num_hidden_layers: 1,
      num_attention_heads: 2, num_key_value_heads: 2, eos_token_id: tokenizer.eos_token_id
    )
    transformers.AutoModelForCausalLM.from_config(config).save_pretrained(path)
    path
  end

  # Only a model this registered is removed: the name is random, and an export that failed registered nothing.
  def registered(model, **options)
    name = model.export_to_ollama("rpeft-integration-#{SecureRandom.hex(8)}", **options)
    modelfile, = Open3.capture2e(RPEFT::Ollama.tools['ollama'], 'show', name, '--modelfile')

    yield name, modelfile
  ensure
    Open3.capture2e(RPEFT::Ollama.tools['ollama'], 'rm', name) if name
  end

  def rendered(path, **request)
    body = ask(path, **request, _debug_render_only: true)
    body.dig('_debug_info', 'rendered_template') || flunk("Ollama rendered no prompt: #{body}")
  end

  def ask(path, **request)
    # The server the ollama command talks to.
    host = ENV.fetch('OLLAMA_HOST', 'localhost')
    host = "http://#{host}#{':11434' unless host.match?(/:\d+\z/)}" unless host.include?('://')

    response = Net::HTTP.post(URI("#{host}#{path}"), request.merge(stream: false).to_json, 'Content-Type' => 'application/json')
    JSON.parse(response.body)
  end

  def trained_instruction(input)
    dataset = RPEFT::Dataset.coerce([{instruction: QUESTION, input: input, output: 'A language.'}.compact])
    JSON.parse(File.readlines(dataset.path).first)['prompt']
  ensure
    dataset&.discard
  end

  def trained_chat(model, messages)
    tokenizer = PyCall.import_module('transformers').AutoTokenizer.from_pretrained(model.path)
    PyCall.import_module('rpeft_backend._chat').render(tokenizer, messages.map { |message| message.transform_keys(&:to_s) }, true).to_s
  end
end
