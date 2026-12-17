# frozen_string_literal: true

require 'test_helper'

class TestLoRAEvaluate < RPEFTTest
  def setup
    super
    @workdir = Dir.mktmpdir('rpeft_test')
    @adapter_dir = File.join(@workdir, 'adapter')
    FileUtils.mkdir_p(@adapter_dir)
    @instructions = write_jsonl('instructions.jsonl', [
                                  {instruction: 'Say yes', output: 'yes'},
                                  {instruction: 'Count', input: 'one, then', output: 'two'},
                                  {instruction: 'Unused', output: 'three'}
                                ])
  end

  def teardown
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_scores_the_answers_with_and_without_the_adapter_by_exact_match
    evaluation = adapter.evaluate(@instructions)

    assert_equal 2, evaluation.size
    assert_in_delta 1.0, evaluation.fine_tuned_score
    assert_in_delta 0.5, evaluation.baseline_score

    first, second = evaluation.examples

    assert_equal [1, 2, 'prompt 1', 'yes'], [first.number, first.total, first.prompt, first.expected]
    assert_predicate first.fine_tuned, :passed?
    refute_predicate first.baseline, :passed?
    assert_predicate second.fine_tuned, :passed?, 'whitespace around the answer is ignored'
    assert_equal [3, false, 256, true], [first.fine_tuned.new_tokens, first.fine_tuned.cut_off?, first.baseline.new_tokens, first.baseline.cut_off?]
  end

  def test_asks_instruction_examples_in_the_prompt_they_are_trained_on
    adapter.evaluate(@instructions, max_new_tokens: 32, device: :cpu)

    config = evaluate_config

    assert_equal 'fake/model', config['model']
    assert_equal @adapter_dir, config['adapter_path']
    assert_equal ['completion', 32, nil, 'cpu', false, nil],
                 config.values_at('dataset_format', 'max_new_tokens', 'limit', 'device', 'trust_remote_code', 'quantization')
    assert_equal(
      {'prompt' => "### Instruction:\nCount\n\n### Input:\none, then\n\n### Response:\n", 'completion' => 'two'},
      JSON.parse(@backend.datasets[config['dataset_path']][1])
    )
    refute_path_exists config['dataset_path'], 'the normalized copy is removed afterwards'
  end

  def test_passes_messages_through_for_the_backend_to_render
    transcripts = write_jsonl('chats.jsonl', [{messages: [{role: 'user', content: 'hi'}, {role: 'assistant', content: 'hello'}]}])

    adapter.evaluate(transcripts)

    assert_equal ['messages', transcripts], evaluate_config.values_at('dataset_format', 'dataset_path')
  end

  def test_limit_stops_reading_the_dataset_at_that_many_examples
    adapter.evaluate(@instructions, limit: 2)

    assert_equal 2, evaluate_config['limit']
    assert_equal 2, @backend.datasets[evaluate_config['dataset_path']].size

    adapter.evaluate([{instruction: 'a', output: 'b'}, {instruction: 'c', output: 'd'}].each, limit: 1)

    assert_equal 1, @backend.datasets[evaluate_config['dataset_path']].size
  end

  def test_limit_reads_no_record_past_it
    File.write(@instructions, "#{JSON.generate(instruction: 'Say yes', output: 'yes')}\nnot JSON\n")
    records = Enumerator.new do |yielder|
      yielder << {instruction: 'a', output: 'b'}
      raise 'read past the limit'
    end

    adapter.evaluate(@instructions, limit: 1)
    adapter.evaluate(records, limit: 1)

    assert_equal(2, @backend.calls.count { |name, _| name == :evaluate })
  end

  def test_takes_a_scorer_returning_true_or_false
    evaluation = adapter.evaluate(@instructions, scorer: ->(_expected, actual) { !actual.empty? })

    assert_in_delta 1.0, evaluation.baseline_score

    error = assert_raises(RPEFT::ConfigurationError) { adapter.evaluate(@instructions, scorer: ->(_expected, _actual) { 0 }) }

    assert_equal 'scorer must return true or false, got 0', error.message
  end

  def test_yields_each_example_as_it_is_done
    seen = []

    evaluation = adapter.evaluate(@instructions) { |example| seen << example }

    assert_equal evaluation.examples, seen
  end

  def test_what_the_block_raises_ends_the_evaluation_and_is_raised
    calls = 0

    assert_raises(Interrupt) do
      adapter.evaluate(@instructions) do |_example|
        calls += 1
        raise Interrupt
      end
    end
    assert_equal 1, calls
  end

  def test_refuses_a_text_dataset
    texts = write_jsonl('texts.jsonl', [{text: 'User: hi\nAssistant: hello'}])

    error = assert_raises(RPEFT::ConfigurationError) { adapter.evaluate(texts) }

    assert_match(/text records do not set apart/, error.message)
    assert_empty @backend.calls
  end

  def test_refuses_a_dataset_in_another_format_than_the_adapter_was_trained_on
    trained_on_messages = adapter(metadata: {'training' => {'dataset_format' => 'messages'}})

    error = assert_raises(RPEFT::ConfigurationError) { trained_on_messages.evaluate(@instructions) }

    assert_equal 'the adapter was trained on messages records, so it is evaluated on them, but the evaluation dataset holds instruction records', error.message
    assert_empty @backend.calls

    [nil, 5, 'chat', {}].each do |recorded|
      adapter(metadata: {'training' => {'dataset_format' => recorded}}).evaluate(@instructions)
    end

    assert_equal(4, @backend.calls.count { |name, _| name == :evaluate })
  end

  def test_refuses_an_adapter_trained_on_text_records_as_one_that_cannot_be_evaluated
    error = assert_raises(RPEFT::ConfigurationError) { adapter(metadata: {'training' => {'dataset_format' => 'text'}}).evaluate(@instructions) }

    assert_match(/trained on text records, which set no expected answer apart, so it cannot be evaluated/, error.message)
    assert_empty @backend.calls
  end

  def test_refuses_an_adapter_whose_base_model_cannot_be_had_back_by_disabling_it
    [
      {'bias' => 'all'}, {'bias' => 'lora_only'}, {'init_lora_weights' => 'pissa_niter_4'}, {'init_lora_weights' => 'OLoRA'},
      {'layer_replication' => [[0, 2], [1, 2]]}, {'peft_type' => 'LOHA'}
    ].each do |config|
      File.write(File.join(@adapter_dir, 'adapter_config.json'), JSON.generate({'bias' => 'none'}.merge(config)))

      assert_raises(RPEFT::ConfigurationError, config.inspect) { adapter.evaluate(@instructions) }
    end
    assert_empty @backend.calls

    [{'init_lora_weights' => true}, {'layer_replication' => nil}, {'layer_replication' => []}, {'peft_type' => 'LORA'}].each do |config|
      File.write(File.join(@adapter_dir, 'adapter_config.json'), JSON.generate({'bias' => 'none'}.merge(config)))
      adapter.evaluate(@instructions)
    end

    assert_equal(4, @backend.calls.count { |name, _| name == :evaluate })
  end

  def test_loads_the_base_model_as_the_adapter_was_trained_and_says_so
    evaluation = adapter(metadata: {'training' => {'quantization' => 'nf4'}}).evaluate(@instructions)

    assert_equal 'nf4', evaluate_config['quantization']
    assert_equal :nf4, evaluation.quantization
  end

  def test_refuses_invalid_arguments_before_reaching_the_backend
    [
      [{max_new_tokens: 0}, 'max_new_tokens must be a positive Integer, got 0'],
      [{limit: 0}, 'limit must be a positive Integer or nil, got 0'],
      [{limit: '2'}, 'limit must be a positive Integer or nil, got "2"'],
      [{scorer: 'exact'}, 'scorer must respond to call']
    ].each do |options, message|
      error = assert_raises(RPEFT::ConfigurationError) { adapter.evaluate(@instructions, **options) }

      assert_includes error.message, message
    end
    assert_raises(RPEFT::GenerationError) do
      RPEFT::LoRA::Adapter.new(path: @adapter_dir, base_model: nil).evaluate(@instructions)
    end
    assert_empty @backend.calls
  end

  def test_examples_convert_to_a_hash_with_their_answers
    example = adapter.evaluate(@instructions).examples.first

    assert_equal(
      {number: 1, total: 2, prompt: 'prompt 1', expected: 'yes',
       fine_tuned: {text: 'yes', passed: true, new_tokens: 3, cut_off: false},
       baseline: {text: 'no', passed: false, new_tokens: 256, cut_off: true}},
      example.to_h
    )
  end

  private

  def adapter(metadata: {})
    RPEFT::LoRA::Adapter.new(path: @adapter_dir, base_model: 'fake/model', metadata: metadata)
  end

  def evaluate_config
    @backend.calls.reverse.find { |name, _| name == :evaluate }.last
  end

  def write_jsonl(name, records)
    path = File.join(@workdir, name)
    File.write(path, records.map { |record| "#{JSON.generate(record)}\n" }.join)
    path
  end
end
