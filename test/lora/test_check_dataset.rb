# frozen_string_literal: true

require 'test_helper'

class TestLoRACheckDataset < RPEFTTest
  def setup
    super
    @workdir = Dir.mktmpdir('rpeft_test')
  end

  def teardown
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_reports_what_the_backend_finds_in_the_file_it_reads
    path = write('chat.jsonl', [messages, '', messages, messages])
    respond_with(backend_result(
                   records: 3, kept: 1,
                   errors: [{'line' => 4, 'record' => 2, 'kind' => 'role', 'message' => 'has a message whose role is not system, user, or assistant'}],
                   skipped: [{'line' => 5, 'record' => 3}]
                 ))

    report = check(path)

    refute_predicate report, :ok?
    assert_equal [:messages, 3, 1], [report.format, report.examples, report.kept]
    assert_equal([['line 4', 'role']], report.errors.map { |error| [error.location, error.kind] })
    assert_equal ['line 5'], report.skipped.map(&:location)
    assert_equal({min: 10, median: 20, max: 30}, report.tokens)
    assert_equal ['messages', path, 64, false, false],
                 check_config.values_at('dataset_format', 'dataset_path', 'max_length', 'train_on_prompt', 'trust_remote_code')
  end

  def test_instruction_records_keep_their_source_lines_through_normalization
    path = write('instructions.jsonl', [{instruction: 'a', output: 'b'}, '', {instruction: 'c'}, 'not json', {instruction: 'e', output: 'f'}])
    respond_with(backend_result(records: 2, kept: 1, skipped: [{'line' => 2, 'record' => 2}]))

    report = check(path)

    assert_equal ['completion', 2], [check_config['dataset_format'], @backend.datasets[check_config['dataset_path']].size]
    assert_equal([['line 3', 'field'], ['line 4', 'json']], report.errors.map { |error| [error.location, error.kind] })
    assert_equal ['line 5'], report.skipped.map(&:location), 'the second normalized record is line 5 of the source'
    assert_equal [4, 1, 2], [report.examples, report.kept, report.error_count]
    refute_path_exists check_config['dataset_path'], 'the normalized copy is removed afterwards'
  end

  def test_warnings_name_both_records_and_leave_the_dataset_ok
    path = write('instructions.jsonl', [{instruction: 'a', output: 'b'}, '', {instruction: 'c'}, {instruction: 'e', output: 'f'}, {instruction: 'e', output: 'g'}])
    evaluation = write('eval.jsonl', ['', {instruction: 'x', output: 'y'}, {instruction: 'e', output: 'z'}])
    respond_with(backend_result(records: 3, kept: 3, warnings: [
                                  warning(1, 'leak', 1), warning(2, 'leaked_prompt', 2), warning(3, 'conflict', 2), warning(3, 'duplicate', 1)
                                ]))

    report = RPEFT::LoRA.check_dataset(model: 'fake/model', dataset: path, eval_dataset: evaluation, max_length: 64)

    assert_equal([
                   ['line 1', 'leak', 'is the same example as line 2 of the evaluation dataset', 'line 2'],
                   ['line 4', 'leak', 'has the prompt of line 3 of the evaluation dataset', 'line 3'],
                   ['line 5', 'conflict', 'has the same prompt as line 4 and another answer', 'line 4'],
                   ['line 5', 'duplicate', 'is the same example as line 1', 'line 1']
                 ], report.warnings.map { |found| [found.location, found.kind, found.message, found.related] })
    assert_equal 4, report.warning_count
    assert_equal({'leak' => 2, 'conflict' => 1, 'duplicate' => 1}, report.warning_counts)
    assert_equal ['line 3'], report.errors.map(&:location)
    assert_equal 'completion', check_config['dataset_format']
    refute_equal evaluation, check_config['eval_dataset_path'], 'the evaluation dataset is normalized as well'
    refute_path_exists check_config['eval_dataset_path']
  end

  def test_warnings_leave_ok_true
    respond_with(backend_result(records: 2, kept: 2, warnings: [warning(2, 'duplicate', 1)]))

    report = check(write('text.jsonl', [{text: 'a'}, {text: 'a'}]))

    assert_predicate report, :ok?
    assert_equal({'leak' => 0, 'conflict' => 0, 'duplicate' => 1}, report.warning_counts)
  end

  def test_warnings_on_ruby_records_go_by_number
    respond_with(backend_result(records: 2, kept: 2, warnings: [warning(2, 'leak', 1)]))
    records = [{text: 'a'}, {text: 'b'}]
    evaluation = RPEFT::Dataset.from_records([{text: 'b'}])
    report = RPEFT::LoRA.check_dataset(model: 'fake/model', dataset: records, eval_dataset: evaluation)

    assert_equal ['record 2', 'is the same example as record 1 of the evaluation dataset'], [report.warnings.first.location, report.warnings.first.message]
    assert_path_exists evaluation.path, 'a Dataset belongs to the caller'
  ensure
    evaluation&.discard
  end

  def test_text_and_instruction_records_are_not_compared
    RPEFT::LoRA.check_dataset(model: 'fake/model', dataset: [{text: 'a'}], eval_dataset: [{instruction: 'a', output: 'b'}])

    assert_nil check_config['eval_dataset_path']
  end

  def test_refuses_an_evaluation_dataset_there_is_nothing_to_compare_with
    {'not json' => /cannot be compared with: line 1 is not valid JSON/, '' => /cannot be compared with: holds no records/}.each do |line, message|
      error = assert_raises(RPEFT::DatasetError) {
        RPEFT::LoRA.check_dataset(model: 'fake/model', dataset: [{text: 'a'}], eval_dataset: write('eval.jsonl', [line]))
      }

      assert_match message, error.message
    end
    assert_empty @backend.calls
  end

  def test_an_interrupt_leaves_no_copy_of_either_dataset
    copies = -> { Dir.glob(File.join(Dir.tmpdir, 'rpeft-check-*')) }
    before = copies.call
    @backend.define_singleton_method(:check_dataset) do |_config|
      raise Interrupt
    end

    assert_raises(Interrupt) do
      RPEFT::LoRA.check_dataset(model: 'fake/model', dataset: [{instruction: 'a', output: 'b'}], eval_dataset: [{instruction: 'c', output: 'd'}])
    end
    assert_empty copies.call - before
  end

  def test_an_instruction_line_not_in_utf8_is_an_error_as_it_stops_training
    path = File.join(@workdir, 'instructions.jsonl')
    File.binwrite(path, "#{JSON.generate(instruction: 'a', output: 'b')}\n{\"instruction\": \"\xFF\", \"output\": \"b\"}\n")

    report = check(path)

    assert_equal([['line 2', 'encoding']], report.errors.map { |error| [error.location, error.kind] })
    error = assert_raises(RPEFT::DatasetError) { RPEFT::Dataset.coerce(path) }
    assert_match(/line 2: dataset is not valid UTF-8/, error.message)

    # A first line not in UTF-8 leaves no format to read the rest in, in the check as in training.
    File.binwrite(path, "\n{\"text\": \"\xFF\"}\n#{JSON.generate(text: 'ok')}\n")

    report = check(path)

    assert_equal([['line 2', 'encoding']], report.errors.map { |error| [error.location, error.kind] })
    error = assert_raises(RPEFT::DatasetError) { RPEFT::Dataset.coerce(path) }
    assert_match(/line 2: dataset is not valid UTF-8/, error.message)
  end

  def test_stops_at_a_first_record_that_gives_no_format_as_training_does
    {
      'not json' => 'json',
      JSON.generate(prompt: 'a') => 'format',
      JSON.generate(messages: [{role: 'bot', content: 'x'}]) => 'format'
    }.each do |first, kind|
      path = write('first.jsonl', ['', first, messages])

      report = check(path)

      refute_predicate report, :ok?
      assert_equal([['line 2', kind]], report.errors.map { |error| [error.location, error.kind] }, first)
    end
    assert_empty @backend.calls
  end

  def test_ruby_records_go_through_what_from_records_does_to_each
    records = [{text: 'a'}, 'not a Hash', {text: 'b', unused: Float::NAN}, {text: 'c'}]
    respond_with(backend_result(records: 2, kept: 1, skipped: [{'line' => 2, 'record' => 2}]))

    report = check(records)

    assert_equal([['record 2', 'record'], ['record 3', 'json']], report.errors.map { |error| [error.location, error.kind] })
    assert_equal ['record 4'], report.skipped.map(&:location)
    assert_equal 2, @backend.datasets[check_config['dataset_path']].size
  end

  def test_an_enumerable_whose_each_needs_a_block_is_read_as_in_training
    records = Class.new {
      include Enumerable

      def each
        yield({text: 'a'})
        yield 'not a hash'
      end
    }.new
    respond_with(backend_result(records: 1, kept: 1))

    report = check(records)

    assert_equal([['record 2', 'record']], report.errors.map { |error| [error.location, error.kind] })
  end

  def test_an_interrupt_while_reading_leaves_no_copy_of_the_dataset
    records = Enumerator.new { |yielder|
      yielder << {text: 'private'}
      raise Interrupt
    }
    copies = -> { Dir.glob(File.join(Dir.tmpdir, 'rpeft-check-*')) }
    before = copies.call

    assert_raises(Interrupt) do
      check(records)
    end
    assert_empty copies.call - before
  end

  def test_a_dataset_object_is_read_as_it_is_and_reported_by_record
    dataset = RPEFT::Dataset.coerce(write('instructions.jsonl', [{instruction: 'a', output: 'b'}, {instruction: 'c', output: 'd'}]))
    respond_with(backend_result(records: 2, kept: 1, skipped: [{'line' => 2, 'record' => 2}]))

    report = check(dataset)

    assert_equal ['completion', dataset.path], check_config.values_at('dataset_format', 'dataset_path')
    assert_equal ['record 2'], report.skipped.map(&:location)
    assert_path_exists dataset.path, "the caller's dataset is left alone"
  ensure
    dataset&.discard
  end

  def test_a_dataset_with_no_example_left_is_not_ok
    respond_with(backend_result(records: 1, kept: 0, skipped: [{'line' => 1, 'record' => 1}]))

    report = check(write('chat.jsonl', [messages]))

    refute_predicate report, :ok?
    assert_equal([[nil, 'empty']], report.errors.map { |error| [error.location, error.kind] })

    [[], write('blank.jsonl', ['', ''])].each do |nothing|
      report = check(nothing)

      refute_predicate report, :ok?
      assert_equal([['empty', 'holds no records']], report.errors.map { |error| [error.kind, error.message] })
    end
  end

  def test_lists_twenty_findings_of_each_kind_and_counts_the_rest
    path = write('instructions.jsonl', [{instruction: 'a', output: 'b'}] + Array.new(25) { {instruction: 'x'} })

    report = check(path)

    assert_equal [20, 25], [report.errors.size, report.error_count]
    assert_equal 'line 2', report.errors.first.location
  end

  def test_refuses_invalid_arguments_before_reaching_the_backend
    path = write('chat.jsonl', [messages])

    assert_raises(RPEFT::ConfigurationError) do
      RPEFT::LoRA.check_dataset(model: '', dataset: path)
    end
    assert_raises(RPEFT::ConfigurationError) do
      RPEFT::LoRA.check_dataset(model: 'fake/model', dataset: path, max_length: 0)
    end
    assert_raises(RPEFT::ConfigurationError) do
      RPEFT::LoRA.check_dataset(model: 'fake/model', dataset: path, train_on_prompt: 'yes')
    end
    assert_raises(RPEFT::DatasetError) do
      RPEFT::LoRA.check_dataset(model: 'fake/model', dataset: File.join(@workdir, 'missing.jsonl'))
    end
    assert_empty @backend.calls
  end

  private

  def check(dataset)
    RPEFT::LoRA.check_dataset(model: 'fake/model', dataset: dataset, max_length: 64)
  end

  def respond_with(result)
    @backend = FakeBackend.new(responses: {check_dataset: result})
    RPEFT.backend = @backend
  end

  def check_config
    @backend.calls.reverse.find { |name, _| name == :check_dataset }.last
  end

  def backend_result(records:, kept:, errors: [], skipped: [], warnings: [])
    {'records' => records, 'kept' => kept, 'tokens' => {'min' => 10, 'median' => 20, 'max' => 30},
     'errors' => errors, 'error_count' => errors.size, 'skipped' => skipped, 'skipped_count' => skipped.size,
     'warnings' => warnings, 'warning_counts' => warnings.map { |entry| entry['kind'].sub('leaked_prompt', 'leak') }.tally}
  end

  def warning(record, kind, other)
    {'line' => record, 'record' => record, 'kind' => kind, 'other' => {'line' => other, 'record' => other}}
  end

  def messages
    {messages: [{role: 'user', content: 'hi'}, {role: 'assistant', content: 'hello'}]}
  end

  # Each entry is a record, or a String written as the line itself.
  def write(name, lines)
    path = File.join(@workdir, name)
    File.write(path, lines.map { |line| "#{line.is_a?(String) ? line : JSON.generate(line)}\n" }.join)
    path
  end
end
