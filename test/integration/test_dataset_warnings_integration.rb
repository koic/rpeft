# frozen_string_literal: true

require 'test_helper'

# What check_dataset warns of, with a real tokenizer; see test_lora_integration.rb for what the environment needs.
class TestDatasetWarningsIntegration < Minitest::Test
  TINY_LLAMA = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
  # Renders what a message holds beyond role and content, and strips the contents, as some templates do.
  TEMPLATE = '{% for m in messages %}<{{ m.role }}{{ m.name or "" }}{{ m.meta | tojson if m.meta else "" }}>{{ m.content.strip() }}</s>{% endfor %}' \
             '{% if add_generation_prompt %}<assistant>{% endif %}'

  def setup
    skip('set RPEFT_INTEGRATION=1 to run integration tests') unless ENV['RPEFT_INTEGRATION'] == '1'

    RPEFT.backend = nil
    RPEFT.check
    @workdir = Dir.mktmpdir('rpeft_integration')
    @model = tokenizer_with(TEMPLATE)
  end

  def teardown
    RPEFT.backend = nil
    @datasets&.each(&:discard)
    FileUtils.remove_entry(@workdir) if @workdir
  end

  def test_instruction_records
    records = [ask('Q1', 'A'), ask('Q2', 'B'), ask('Q1', 'A'), ask('Q1', 'C'), ask('Q1', 'A'), ask(' Q1', 'D'), ask('Q3', 'E'), ask('Q4', 'F')]
    evaluation = [ask('Q3', 'E'), ask('Q4', 'other')]
    expected = [
      [3, 'duplicate', 'is the same example as %s1'], [4, 'conflict', 'has the same prompt as %s1 and another answer'], [5, 'duplicate', 'is the same example as %s1'],
      [7, 'leak', 'is the same example as %s1 of the evaluation dataset'], [8, 'leak', 'has the prompt of %s2 of the evaluation dataset']
    ]

    assert_warnings expected, records, evaluation
    assert_warnings expected, records, evaluation, train_on_prompt: true
  end

  def test_one_warning_a_record_and_the_evaluation_dataset_first
    records = [ask('Q', 'A'), ask('Q', 'A'), ask('Q', 'B'), ask('P', ''), ask('P', 'C')]

    assert_equal [[1, 'leak', 'line 1'], [2, 'leak', 'line 1'], [3, 'leak', 'line 1'], [5, 'conflict', 'line 4']], found(records, evaluation: [ask('Q', 'A')])
  end

  def test_a_leak_names_the_first_example_with_the_prompt
    evaluation = write('eval.jsonl', [ask('Q', 'A'), ask('Q', 'B')])
    report = RPEFT::LoRA.check_dataset(model: @model, dataset: write('train.jsonl', [ask('Q', 'B')]), eval_dataset: evaluation)

    assert_equal ['has the prompt of line 1 of the evaluation dataset'], report.warnings.map(&:message)
  end

  # The two render alike, and differ in where the answer begins.
  def test_the_same_text_trained_on_from_elsewhere_is_another_example
    records = [ask('Q', "a\n\n### Response:\nb"), ask("Q\n\n### Response:\na", 'b')]

    assert_empty found(records)
    assert_equal [[2, 'duplicate', 'line 1']], found(records, train_on_prompt: true)
  end

  def test_text_records
    records = [{text: 'one'}, {text: 'two'}, {text: 'one'}, {text: 'one '}, {text: 'three'}]
    expected = [[3, 'duplicate', 'is the same example as %s1'], [5, 'leak', 'is the same example as %s2 of the evaluation dataset']]

    assert_warnings expected, records, [{text: 'other'}, {text: 'three'}]
  end

  def test_messages_records
    records = [
      chat('Q1', 'A'), chat('Q1', 'B'), chat('Q1', 'A'), chat('Q1', ' A '), chat({content: 'Q1', name: 'Bob'}, 'C'),
      chat({content: 'Q2', meta: {a: 1, b: 2}}, 'D'), chat({content: 'Q2', meta: {b: 2, a: 1}}, 'E'),
      chat('Q3', 'x', 'more', 'F'), chat('Q3', 'x', 'more', 'G'), chat('Q4', 'H')
    ]
    expected = [
      [2, 'conflict', 'has the same prompt as %s1 and another answer'], [3, 'duplicate', 'is the same example as %s1'], [4, 'duplicate', 'is the same example as %s1'],
      [9, 'conflict', 'has the same prompt as %s8 and another answer'], [10, 'leak', 'has the prompt of %s1 of the evaluation dataset']
    ]

    assert_warnings expected, records, [chat('Q4', 'other')]
    assert_warnings expected, records, [chat('Q4', 'other')], train_on_prompt: true
  end

  # The third is no duplicate of the first, as what follows the answer differs, but contradicts the second as much.
  def test_an_answer_given_before_still_conflicts_with_another
    records = [chat('Q', 'A', 'x'), chat('Q', 'B'), chat('Q', 'A', 'y')]

    assert_equal [[2, 'conflict', 'line 1'], [3, 'conflict', 'line 2']], found(records)
  end

  def test_transcripts_without_a_reply_are_compared_whole
    records = [chat('Q'), chat('Q'), chat('P')]

    assert_equal [[2, 'duplicate', 'line 1'], [3, 'leak', 'line 1']], found(records, evaluation: [chat('P')], train_on_prompt: true)
  end

  def test_what_max_length_cuts_is_not_judged_by_what_is_gone
    long = 'word ' * 60
    # Kept for their first replies; the last question is cut, and the answers that differ with it.
    records = [chat('Q', 'A', long, 'yes'), chat('Q', 'A', long, 'no'), chat('Q', 'A', "#{long}!", 'maybe')]

    assert_equal [[2, 'duplicate', 'line 1'], [3, 'duplicate', 'line 1']], found(records, max_length: 40)
    assert_equal [[2, 'conflict', 'line 1']], found(records, max_length: 512)

    evaluation = [chat('Q', 'A', long, 'other')]

    assert_equal [[1, 'leak', 'line 1']], found([records.first], evaluation: evaluation, max_length: 512)
    # Alike for training once cut, but whether the last question leaks is no longer to be seen.
    assert_empty found([records.first], evaluation: evaluation, max_length: 40)
  end

  def test_records_training_would_not_train_on_are_not_compared
    path = write('bad.jsonl', [ask('Q', 'A'), {instruction: 'Q', output: 1}, 'not json', ask('Q', 'A')])

    assert_equal [[4, 'duplicate', 'line 1']], found(path)
    # Skipped, as max_length leaves nothing of the answer.
    long = 'word ' * 60

    report = RPEFT::LoRA.check_dataset(model: @model, dataset: [ask(long, 'A'), ask(long, 'B')], max_length: 40)

    assert_equal [2, 0], [report.skipped_count, report.warning_count]
    records = [{text: 'a'}, {other: 1}, {text: 'a'}]

    assert_equal [[3, 'duplicate', 'record 1']], found(dataset(records))
  end

  # As one that writes the time: what the second rendering gives says nothing about the example.
  def test_a_template_that_renders_otherwise_each_time_has_no_prompt
    PyCall.exec(<<~PYTHON)
      from rpeft_backend import _chat
      rpeft_test_render = _chat.render
      rpeft_test_renders = [0]
      def rpeft_test_changing_render(tokenizer, messages, add_generation_prompt=False):
          # The first of each record is the example itself; those after it are its segments.
          rpeft_test_renders[0] += 1
          first = rpeft_test_renders[0] % 4 == 1
          return ("" if first else "later ") + rpeft_test_render(tokenizer, messages, add_generation_prompt)
      _chat.render = rpeft_test_changing_render
    PYTHON

    assert_empty found([chat('Q', 'A'), chat('Q', 'B')], train_on_prompt: true)
    assert_equal 8, PyCall.eval('rpeft_test_renders[0]')
  ensure
    PyCall.exec('_chat.render = rpeft_test_render')
  end

  def test_many_repeated_examples_do_not_hide_the_others
    records = Array.new(26) { ask('Q', 'A') } + [ask('Q', 'B'), ask('P', 'C'), ask('R', 'D')]
    report = RPEFT::LoRA.check_dataset(model: @model, dataset: records, eval_dataset: [ask('P', 'C'), ask('R', 'other')])

    assert_equal({'leak' => 2, 'conflict' => 1, 'duplicate' => 25}, report.warning_counts)
    assert_equal 28, report.warning_count
    assert_equal %w(leak leak conflict) + (['duplicate'] * 20), report.warnings.map(&:kind)
    assert_equal [28, 29, 27, 2, 3], report.warnings.first(5).map(&:record)
  end

  def test_text_and_instruction_records_share_no_form
    assert_empty found([{text: "### Instruction:\nQ\n\n### Response:\nA"}], evaluation: [ask('Q', 'A')])
  end

  def test_the_sample_dataset_has_nothing_to_warn_of
    examples = File.expand_path('../../examples', __dir__)
    report = RPEFT::LoRA.check_dataset(model: @model, dataset: File.join(examples, 'ruby_answers.jsonl'))

    assert_equal [40, 0], [report.kept, report.warning_count]
  end

  private

  # Keeps a copy of the records in a directory of its own, given back in teardown.
  def dataset(records)
    RPEFT::Dataset.from_records(records).tap { |made| (@datasets ||= []) << made }
  end

  def ask(instruction, output)
    {instruction: instruction, output: output}
  end

  def chat(*turns)
    {messages: turns.each_with_index.map { |turn, index| {role: index.even? ? 'user' : 'assistant'}.merge(turn.is_a?(Hash) ? turn : {content: turn}) }}
  end

  # The same as a file, whose records are told by line, and as Ruby records and a Dataset, told by number.
  def assert_warnings(expected, records, evaluation, **options)
    {'line ' => ->(list, name) { write(name, list) }, 'record ' => ->(list, _name) { list }}.each do |place, given|
      report = RPEFT::LoRA.check_dataset(
        model: @model, dataset: given.call(records, 'train.jsonl'), eval_dataset: given.call(evaluation, 'eval.jsonl'), **options
      )

      ordered = %w(leak conflict duplicate).flat_map { |group| expected.select { |_number, kind, _message| kind == group } }

      assert_equal(ordered.map { |number, kind, message| ["#{place}#{number}", kind, message.sub('%s', place)] },
                   report.warnings.map { |warning| [warning.location, warning.kind, warning.message] })
      assert_predicate report, :ok?
      assert_equal expected.size, report.warning_count
    end
    given = dataset(records)

    assert_equal(expected.map { |number, kind, _message| [number, kind] },
                 found(given, evaluation: dataset(evaluation), **options).map { |number, kind, _related| [number, kind] })
  end

  def found(dataset, evaluation: nil, **options)
    dataset, evaluation = [[dataset, 'train.jsonl'], [evaluation, 'eval.jsonl']].map { |value, name| value.is_a?(Array) ? write(name, value) : value }
    RPEFT::LoRA.check_dataset(model: @model, dataset: dataset, eval_dataset: evaluation, **options).warnings.map { |warning|
      [warning.line || warning.record, warning.kind, warning.related]
    }.sort_by(&:first)
  end

  def write(name, lines)
    path = File.join(@workdir, name)
    File.write(path, lines.map { |line| "#{line.is_a?(String) ? line : JSON.generate(line)}\n" }.join)
    path
  end

  def tokenizer_with(template)
    tokenizer = PyCall.import_module('transformers').AutoTokenizer.from_pretrained(TINY_LLAMA)
    tokenizer.chat_template = template
    path = File.join(@workdir, 'model')
    tokenizer.save_pretrained(path)
    PyCall.import_module('transformers').AutoConfig.from_pretrained(TINY_LLAMA).save_pretrained(path)
    path
  end
end
