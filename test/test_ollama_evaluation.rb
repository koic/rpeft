# frozen_string_literal: true

require 'test_helper'
require 'net/http'
require 'open3'
require 'rbconfig'
require_relative 'support/ollama_server'

class TestOllamaEvaluation < RPEFTTest
  INSTRUCTION = {'template' => RPEFT::Ollama::INSTRUCTION_TEMPLATE, 'parameters' => "stop \"x\"\ntemperature 0"}.freeze
  CHAT = {'template' => '{{ range .Messages }}{{ .Content }}{{ end }}', 'parameters' => 'temperature 0'}.freeze
  INSTRUCTIONS = [{instruction: 'Say yes', output: 'yes'}, {instruction: 'Add', input: '1 and 2', output: '3'}].freeze
  MESSAGES = [
    {messages: [{role: 'system', content: 'Be brief.'}, {role: 'user', content: 'Hi'}, {role: 'assistant', content: 'hello'}]},
    {messages: [{role: 'user', content: 'Bye', name: 'Matz'}, {role: 'assistant', content: 'bye'}]}
  ].freeze

  def setup
    super
    @workdir = Dir.mktmpdir('rpeft_test')
    @env = save_env('OLLAMA_HOST')
    ENV.delete('OLLAMA_HOST')
  end

  def teardown
    @server&.stop
    restore_env(@env)
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_asks_an_instruction_as_the_template_expects_it
    evaluation = evaluate(INSTRUCTIONS, show: INSTRUCTION, answers: %W(yes 2\n))

    assert_equal ['Say yes', "Add\n\n### Input:\n1 and 2"], prompts
    assert_equal ['/api/generate'], @server.questions.map(&:path).uniq
    assert_equal [0.5, 2], [evaluation.score, evaluation.size]

    first, second = evaluation.examples

    assert_equal [1, 2, 'Say yes', 'yes'], [first.number, first.total, first.prompt, first.expected]
    assert_equal ['yes', true, 3, false], [first.answer.text, first.answer.passed?, first.answer.new_tokens, first.answer.cut_off?]
    refute_predicate second.answer, :passed?
    assert_equal({text: 'yes', passed: true, new_tokens: 3, cut_off: false}, first.to_h[:answer])
  end

  # So the prompt Ollama makes of it is the one the dataset trains on.
  def test_the_template_gives_the_prompt_of_the_training_back
    evaluate(INSTRUCTIONS, show: INSTRUCTION, answers: %w(yes 3))
    dataset = RPEFT::Dataset.from_records(INSTRUCTIONS)
    trained = File.readlines(dataset.path).map { |line| JSON.parse(line)['prompt'] }

    assert_equal(trained, prompts.map { |prompt| RPEFT::Ollama::INSTRUCTION_TEMPLATE.sub('{{ .Prompt }}') { prompt } })
  ensure
    dataset&.discard
  end

  def test_gives_a_model_that_passes_prompts_through_the_whole_one
    evaluate(INSTRUCTIONS, answers: %w(yes 3))

    assert_equal ["### Instruction:\nSay yes\n\n### Response:\n", "### Instruction:\nAdd\n\n### Input:\n1 and 2\n\n### Response:\n"], prompts
  end

  def test_asks_a_transcript_as_a_chat_without_its_last_reply
    evaluation = evaluate(MESSAGES, show: CHAT, answers: %w(hello no))

    assert_equal ['/api/chat'], @server.questions.map(&:path).uniq
    assert_equal [{'role' => 'system', 'content' => 'Be brief.'}, {'role' => 'user', 'content' => 'Hi'}], @server.questions.first.body['messages']
    assert_equal @server.questions.first.body['messages'], evaluation.examples.first.prompt
    assert_equal [{'role' => 'user', 'content' => 'Bye'}], @server.questions.last.body['messages'], 'what training leaves out'
    assert_equal %w(hello bye), evaluation.examples.map(&:expected)
    assert_in_delta 0.5, evaluation.score
  end

  # Ollama cuts a question too long for the context, and says nothing, unless it is asked not to.
  def test_asks_for_the_length_alone_and_for_no_question_to_be_cut
    evaluate(INSTRUCTIONS, show: INSTRUCTION, answers: %w(yes 3), max_new_tokens: 7)
    body = @server.questions.first.body

    assert_equal({'model' => 'support', 'prompt' => 'Say yes', 'stream' => false, 'truncate' => false, 'options' => {'num_predict' => 7}}, body)

    evaluate(MESSAGES, show: CHAT, answers: %w(hello bye))

    assert_equal [false, {'num_predict' => 256}], @server.questions.first.body.values_at('truncate', 'options')
  end

  def test_tells_an_answer_that_was_cut_off
    evaluation = evaluate(INSTRUCTIONS, answers: [{'text' => 'ye', 'done_reason' => 'length', 'eval_count' => 256}, '3'])

    assert_equal([true, false], evaluation.examples.map { |example| example.answer.cut_off? })
    assert_equal 256, evaluation.examples.first.answer.new_tokens
  end

  def test_scores_by_a_scorer_of_the_callers
    evaluation = evaluate(INSTRUCTIONS, answers: %w(YES 4), scorer: ->(expected, actual) { expected.casecmp?(actual) })

    assert_equal([true, false], evaluation.examples.map { |example| example.answer.passed? })
    assert_match(/scorer must return true or false/, assert_raises(RPEFT::ConfigurationError) { evaluate(INSTRUCTIONS, answers: %w(a b), scorer: ->(_, _) {}) }.message)
    assert_match(/scorer must respond to call/, assert_raises(RPEFT::ConfigurationError) { evaluate(INSTRUCTIONS, scorer: 1) }.message)
  end

  def test_compares_by_the_scorer_it_was_made_with
    evaluation = evaluate(INSTRUCTIONS, answers: %w(YES 3), scorer: ->(expected, actual) { expected.casecmp?(actual) })

    assert_in_delta 1.0, evaluation.compare(evaluation.save(File.join(@workdir, 'earlier.jsonl'))).earlier_score
  end

  def test_yields_each_example_as_it_is_done
    seen = []
    evaluation = evaluate(INSTRUCTIONS, answers: %w(yes 3)) { |example| seen << [example, @server.questions.size] }

    assert_equal evaluation.examples.zip([1, 2]), seen
  end

  def test_asks_nothing_further_once_the_block_or_the_scorer_raises
    assert_raises(ArgumentError) do
      evaluate(INSTRUCTIONS, answers: %w(yes 3)) { raise ArgumentError }
    end
    assert @server.wait_until_left
    assert_equal 1, @server.questions.size

    assert_raises(ArgumentError) do
      evaluate(INSTRUCTIONS, answers: %w(yes 3), scorer: ->(_, _) { raise ArgumentError })
    end
    assert_equal 1, @server.questions.size
  end

  def test_tells_whether_the_model_samples
    {nil => true, "stop \"x\"\nnum_ctx 4096" => true, 'temperature 0' => false, "seed 42\ntemperature                    0.0" => false, "temperature 0.8\nseed 42" => true}.each do |parameters, sampled|
      evaluation = evaluate(INSTRUCTIONS, show: {'template' => '{{ .Prompt }}', 'parameters' => parameters}.compact, answers: %w(yes 3))

      assert_equal sampled, evaluation.sampled?, parameters.inspect
    end
  end

  def test_reads_no_further_than_the_limit
    records = [*MESSAGES, 'not json']
    path = write('messages.jsonl', records)
    own = RPEFT::Dataset.new(path)
    [path, own].each do |dataset|
      assert_equal 2, evaluate(dataset, show: CHAT, answers: %w(hello bye), limit: 2).size
    end

    assert_equal 2, evaluate(write('instructions.jsonl', [*INSTRUCTIONS, 'not json']), answers: %w(yes 3), limit: 2).size
    endless = Enumerator.new do |yielder|
      INSTRUCTIONS.each do |record|
        yielder << record
      end
      raise 'read past the limit'
    end

    assert_equal 2, evaluate(endless, answers: %w(yes 3), limit: 2).size
    assert_match(/line 3/, assert_raises(RPEFT::DatasetError) { evaluate(path, show: CHAT) }.message)
  end

  def test_leaves_no_copy_of_the_dataset
    copies = -> { Dir.glob(File.join(Dir.tmpdir, 'rpeft-dataset-*')) }
    before = copies.call
    evaluate(INSTRUCTIONS, answers: %w(yes 3))
    assert_raises(Interrupt) do
      evaluate(INSTRUCTIONS, answers: %w(yes 3)) { raise Interrupt }
    end

    assert_empty copies.call - before
  end

  def test_leaves_a_dataset_to_its_owner
    dataset = RPEFT::Dataset.from_records(INSTRUCTIONS)
    evaluate(dataset, answers: %w(yes 3))

    assert_path_exists dataset.path
  ensure
    dataset&.discard
  end

  # As a server on this machine is not to be reached through one.
  def test_uses_no_proxy_for_this_machine
    names = %w(http_proxy HTTP_PROXY no_proxy NO_PROXY)
    env = save_env(*names)
    names.each do |name|
      ENV.delete(name)
    end
    ENV['http_proxy'] = 'http://127.0.0.1:1'

    assert_equal 2, evaluate(INSTRUCTIONS, answers: %w(yes 3)).size
  ensure
    restore_env(env)
  end

  def test_refuses_a_dataset_it_could_not_score
    good = MESSAGES.first[:messages]
    {
      [{text: 'a'}] => [RPEFT::ConfigurationError, /text records do not set apart/],
      [MESSAGES.first, {messages: [{role: 'tool', content: 'a'}, *good]}] => [RPEFT::DatasetError, /example 2: every message needs a role of system, user, or assistant/],
      [MESSAGES.first, {messages: good[0..1]}] => [RPEFT::DatasetError, /example 2: .* must end with the assistant's reply/],
      [{messages: [good.last]}] => [RPEFT::DatasetError, /after at least one other message/],
      [MESSAGES.first, 7] => [RPEFT::DatasetError, /line 2: dataset line is not a JSON object/]
    }.each do |records, (error, message)|
      assert_refused(error, message, write('bad.jsonl', records), show: CHAT)
    end

    path = File.join(@workdir, 'raw.jsonl')
    {
      # Refused by json 3, and let through by those before it.
      '{"messages":[{"role":"user","content":"\ud800"},{"role":"assistant","content":"a"}]}' => /line 2: dataset is not JSONL|example 2 holds a lone surrogate/,
      "{\"messages\":\"\xFF\"}" => /line 2: dataset is not valid UTF-8/
    }.each do |line, message|
      File.binwrite(path, "#{JSON.generate(MESSAGES.first)}\n#{line}\n")
      assert_refused(RPEFT::DatasetError, message, path, show: CHAT)
    end
  end

  def test_refuses_a_model_registered_for_other_questions
    assert_refused(RPEFT::ConfigurationError, /not registered to take instructions/, INSTRUCTIONS, show: CHAT)
    [INSTRUCTION, {'template' => '{{ .Prompt }}'}].each do |show|
      assert_refused(RPEFT::ConfigurationError, /not registered to chat/, MESSAGES, show: show)
    end
    assert_refused(RPEFT::ConfigurationError, /no model named support/, INSTRUCTIONS, show: [404, {'error' => 'model not found'}])
    assert_refused(RPEFT::GenerationError, /could not tell how support is registered: broken/, INSTRUCTIONS, show: [500, {'error' => 'broken'}])
  end

  # A local server hands the questions on, so where it is says nothing.
  def test_sends_no_question_to_the_cloud
    [{'remote_host' => 'https://ollama.com:443'}, {'remote_model' => 'support'}].each do |remote|
      assert_refused(RPEFT::ConfigurationError, /runs in Ollama's cloud/, INSTRUCTIONS, show: {'template' => '{{ .Prompt }}', **remote})
    end

    %w(support:cloud support:20b-cloud me/support:CLOUD support:8B-Cloud).each do |name|
      assert_refused(RPEFT::ConfigurationError, /runs in Ollama's cloud/, INSTRUCTIONS, name: name)
      assert_empty @server.requests, 'the server is not even asked about it'
    end
    %w(support-cloud cloud cloud:latest support:cloudy).each do |name|
      assert_equal 2, evaluate(INSTRUCTIONS, name: name, answers: %w(yes 3)).size
    end
  end

  def test_names_the_example_ollama_could_not_answer
    {
      [400, {'error' => 'request (3007 tokens) exceeds the available context size (512 tokens)'}] => /example 2: request \(3007 tokens\) exceeds/,
      [500, 'oops'] => /example 2: HTTP status 500/, [200, 'oops'] => /did not answer as Ollama does/, [200, {'done' => true}] => /example 2: Ollama gave no answer/,
      [302, '', "Location: http://127.0.0.1:1/\r\n"] => /example 2: HTTP status 302/
    }.each do |answer, message|
      error = assert_raises(RPEFT::GenerationError, answer.inspect) { evaluate(INSTRUCTIONS, answers: ['yes', answer]) }

      assert_match message, error.message
    end
    assert_raises(RPEFT::GenerationError) { evaluate(MESSAGES, show: CHAT, answers: [[200, {'message' => 'a'}]]) }
  end

  def test_reads_no_answer_without_an_end
    stub_const(RPEFT::Ollama::Client, :MAX_ANSWER_BYTES, 1024 * 1024) do
      error = assert_raises(RPEFT::GenerationError) { evaluate(INSTRUCTIONS, answers: ['yes', [200, 'x' * (3 * 1024 * 1024)]]) }

      assert_match(/answered with more than 1 MB/, error.message)
      assert_equal 2, evaluate(INSTRUCTIONS, answers: ['yes', 'x' * (900 * 1024)]).size
    end
  end

  # net/http reads the end of a chunk even as it is left, which a server that stops there never sends.
  def test_waits_for_nothing_after_an_answer_without_an_end
    server = TCPServer.new('127.0.0.1', 0)
    thread = Thread.new do
      socket = server.accept
      receive(socket)
      socket.write("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n#{(2 * 1024 * 1024).to_s(16)}\r\n")
      socket.write('x' * (2 * 1024 * 1024))
      sleep
    rescue Errno::EPIPE, Errno::ECONNRESET
      nil
    ensure
      socket&.close
    end

    stub_const(RPEFT::Ollama::Client, :MAX_ANSWER_BYTES, 1024 * 1024) do
      error = Timeout.timeout(10) { assert_raises(RPEFT::GenerationError) { RPEFT::Ollama.evaluate('support', INSTRUCTIONS, host: "127.0.0.1:#{server.addr[1]}") } }

      assert_match(/answered with more than 1 MB/, error.message)
    end
  ensure
    thread&.kill&.join
    server&.close
  end

  def test_names_a_server_that_is_not_there
    port = TCPServer.open('127.0.0.1', 0) { |server| server.addr[1] }
    error = assert_raises(RPEFT::DependencyError) { RPEFT::Ollama.evaluate('support', INSTRUCTIONS, host: "127.0.0.1:#{port}") }

    assert_match(%r|no Ollama server at http://127.0.0.1:#{port}|, error.message)
  end

  def test_finds_the_server_as_ollamas_client_does
    {
      nil => 'http://127.0.0.1:11434', '' => 'http://127.0.0.1:11434', ' box ' => 'http://box:11434', 'box:80' => 'http://box:80', ':8080' => 'http://127.0.0.1:8080',
      'http://box' => 'http://box:80', 'https://box' => 'https://box:443', 'https://box:8443/ollama/' => 'https://box:8443/ollama', 'box/ollama' => 'http://box:11434/ollama',
      '0.0.0.0' => 'http://127.0.0.1:11434', '0.0.0.0:8080' => 'http://127.0.0.1:8080', '[::]:8080' => 'http://[::1]:8080', '::' => 'http://[::1]:11434', '::1' => 'http://[::1]:11434',
      '[fe80::1]' => 'http://[fe80::1]:11434', 'https://ollama.com' => 'https://ollama.com:443'
    }.each do |given, expected|
      found = RPEFT::Ollama::Client.address(nil, env: {'OLLAMA_HOST' => given}.compact)

      assert_equal expected, "#{found.scheme}://#{found.host}:#{found.port}#{found.path}", given.inspect
    end
    assert_equal 'given', RPEFT::Ollama::Client.address('given', env: {'OLLAMA_HOST' => 'other'}).host

    ['ftp://box', 'http://', 'a b', 'http://me:secret@box', 'http://box?x=1', 'ollama.com', 'Ollama.com:443', 'ollama.com/api'].each do |given|
      assert_raises(RPEFT::ConfigurationError, given) { RPEFT::Ollama::Client.address(nil, env: {'OLLAMA_HOST' => given}) }
    end
    %w(http://me:secret@box http://me:secret%@box https://box?key=secret).each do |given|
      error = assert_raises(RPEFT::ConfigurationError) { RPEFT::Ollama::Client.address(given, env: {}) }

      refute_includes error.full_message, 'secret'
      assert_nil error.cause
    end
    ['', 1].each do |given|
      assert_raises(RPEFT::ConfigurationError) { RPEFT::Ollama::Client.address(given, env: {}) }
    end
  end

  def test_takes_the_server_of_the_environment
    @server = OllamaServer.new(answers: %w(yes 3))
    ENV['OLLAMA_HOST'] = @server.host

    assert_equal 2, RPEFT::Ollama.evaluate('support', INSTRUCTIONS).size
  end

  def test_refuses_wrong_arguments_before_asking_anything
    assert_refused(RPEFT::ConfigurationError, /max_new_tokens/, INSTRUCTIONS, max_new_tokens: 0)
    assert_refused(RPEFT::ConfigurationError, /limit/, INSTRUCTIONS, limit: 0)
    assert_refused(RPEFT::ConfigurationError, /name must be/, INSTRUCTIONS, name: '-support')
  end

  # So that it runs where the application does.
  def test_needs_no_python
    evaluate(INSTRUCTIONS, answers: %w(yes 3))

    assert_empty @backend.calls

    @server.stop
    @server = OllamaServer.new(answers: %w(yes 3))
    out, status = run_ruby(<<~RUBY)
      module Kernel
        alias rpeft_test_require require
        def require(name) = name.start_with?('pycall') ? raise("required \#{name}") : rpeft_test_require(name)
      end
      require 'rpeft'
      puts RPEFT::Ollama.evaluate('support', [{instruction: 'Say yes', output: 'yes'}], host: '#{@server.host}').score
    RUBY

    assert_predicate status, :success?, out
    assert_includes out, '1.0'
  end

  def test_an_interrupt_ends_an_answer_under_way
    server = TCPServer.new('127.0.0.1', 0)
    reader, writer = IO.pipe
    pid = Process.spawn(RbConfig.ruby, '-I', File.expand_path('../lib', __dir__), script(<<~RUBY), out: writer, err: writer)
      require 'rpeft'
      begin
        RPEFT::Ollama.evaluate('support', [{instruction: 'Say yes', output: 'yes'}], host: '127.0.0.1:#{server.addr[1]}')
      rescue Interrupt
        $stdout.puts 'interrupted'
        $stdout.flush
        sleep
      end
    RUBY
    writer.close
    socket = server.accept
    receive(socket)
    body = JSON.generate('template' => '{{ .Prompt }}')
    socket.write("HTTP/1.1 200 OK\r\nContent-Length: #{body.bytesize}\r\n\r\n#{body}")
    receive(socket)
    Process.kill(:INT, pid)

    assert socket.wait_readable(10), 'the connection was left open'
    assert_nil socket.gets, 'the connection was left open'
    assert_equal "interrupted\n", reader.gets
  ensure
    Process.kill(:KILL, pid) if pid
    socket&.close
    server&.close
    Process.wait(pid) if pid
    reader&.close
  end

  private

  def stub_const(owner, name, value)
    former = owner.send(:remove_const, name)
    owner.const_set(name, value)
    yield
  ensure
    owner.send(:remove_const, name)
    owner.const_set(name, former)
  end

  def evaluate(dataset, name: 'support', show: {'template' => '{{ .Prompt }}', 'parameters' => 'temperature 0'}, answers: [], **options, &block)
    @server&.stop
    @server = OllamaServer.new(show: show, answers: answers)
    RPEFT::Ollama.evaluate(name, dataset, host: @server.host, **options, &block)
  end

  def prompts
    @server.questions.map { |request| request.body['prompt'] }
  end

  def assert_refused(error, message, dataset, **options)
    assert_match(message, assert_raises(error, options.inspect) { evaluate(dataset, **options) }.message)
    assert_empty @server.questions
  end

  def write(name, records)
    path = File.join(@workdir, name)
    File.write(path, records.map { |record| "#{record.is_a?(String) ? record : JSON.generate(record)}\n" }.join)
    path
  end

  def receive(socket)
    length = nil
    while (line = socket.gets.chomp) != ''
      length = line[/\Acontent-length: (\d+)/i, 1] || length
    end
    socket.read(length.to_i)
  end

  def script(content)
    path = File.join(@workdir, 'script.rb')
    File.write(path, content)
    path
  end

  def run_ruby(content)
    Open3.capture2e(RbConfig.ruby, '-I', File.expand_path('../lib', __dir__), script(content))
  end
end
