# frozen_string_literal: true

require 'test_helper'

class TestComparison < RPEFTTest
  SIDES = {adapter: :fine_tuned, ollama: :answer}.freeze

  def setup
    super
    @workdir = Dir.mktmpdir('rpeft_test')
    @path = File.join(@workdir, 'earlier.jsonl')
  end

  def teardown
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_tells_what_was_fixed_and_what_was_broken
    earlier = evaluation([%w(a 1 1), %w(b 2 x), %w(c 3 3), %w(d 4 x), %w(e 5 x)])
    later = evaluation([%w(a 1 1), %w(b 2 2), %w(c 3 y), %w(d 4 y), %w(e 5 5)])

    [earlier, earlier.save(@path)].each do |given|
      comparison = later.compare(given)

      assert_equal [%w(b x 2), %w(e x 5)], changes(comparison.fixed)
      assert_equal [%w(c 3 y)], changes(comparison.broken)
      assert_same later.examples[2], comparison.broken.first.example
      assert_equal [true, false], [comparison.broken.first.before.passed?, comparison.broken.first.after.passed?]
      assert_equal [5, 0, 0], [comparison.size, comparison.added, comparison.removed]
      assert_equal [0.6, 0.4], [comparison.score, comparison.earlier_score]
      refute_predicate comparison, :worse?
    end
    assert_predicate earlier.compare(later), :worse?
    refute_predicate later.compare(later), :worse?
  end

  # As a test dataset grows, and is put into another order.
  def test_matches_questions_by_their_prompt
    earlier = evaluation([%w(a 1 1), %w(gone 2 2), %w(b 3 x), %w(gone-too 4 4)])
    comparison = evaluation([%w(b 3 3), %w(new 9 x), %w(a 1 x)]).compare(earlier)

    assert_equal [[%w(b x 3)], [%w(a 1 x)]], [changes(comparison.fixed), changes(comparison.broken)]
    assert_equal [2, 1, 2], [comparison.size, comparison.added, comparison.removed]
    assert_equal [0.5, 0.5], [comparison.score, comparison.earlier_score], 'only the questions of both count'
  end

  def test_matches_a_prompt_that_occurs_twice_in_order
    twice = evaluation([%w(a 1 1), %w(a 2 x)])
    comparison = evaluation([%w(a 1 x), %w(a 2 2)]).compare(twice)

    assert_equal [[%w(a x 2)], [%w(a 1 x)]], [changes(comparison.fixed), changes(comparison.broken)]

    once = evaluation([%w(a 1 1)])

    assert_equal([1, 1, 0], twice.compare(once).then { |found| [found.size, found.added, found.removed] })
    assert_equal([1, 0, 1], once.compare(twice).then { |found| [found.size, found.added, found.removed] })
  end

  # So a mistake in the dataset or the scorer, once corrected, does not look like a change of the model.
  def test_judges_the_earlier_answers_as_the_later_ones
    earlier = evaluation([%w(a wrong yes), %w(b 2 TWO)])
    corrected = evaluation([%w(a yes yes), %w(b two two)], scorer: ->(expected, actual) { expected.casecmp?(actual) })
    comparison = corrected.compare(earlier.save(@path))

    assert_empty comparison.fixed + comparison.broken
    assert_in_delta 1.0, comparison.earlier_score

    careless = evaluation([%w(a yes yes)], scorer: ->(_, _) {})

    assert_match(/scorer must return true or false/, assert_raises(RPEFT::ConfigurationError) { careless.compare(earlier) }.message)
  end

  def test_keeps_the_scorer_an_evaluation_was_made_with
    RPEFT.backend = FakeBackend.new(responses: {evaluate_examples: [{'expected' => 'yes', 'fine_tuned' => 'YES', 'baseline' => 'no'}]})
    adapter = RPEFT::LoRA::Adapter.new(path: @workdir, base_model: 'fake/base')
    evaluation = adapter.evaluate([{instruction: 'Say yes', output: 'yes'}], scorer: ->(expected, actual) { expected.casecmp?(actual) })

    assert_in_delta 1.0, evaluation.compare(evaluation.save(@path)).earlier_score
  end

  def test_saves_and_reads_back_any_text
    texts = ["two\nlines", 'a "quote" \\n', "\e[2Jclear\t\u0000", "\u65e5\u672c\u8a9e \u{1F48E}", '', "\u2028"]
    prompts = {adapter: 'question'.method(:+), ollama: ->(number) { [{'role' => 'user', 'content' => "question #{number}\n"}] }}
    SIDES.each_key do |kind|
      kept = evaluation(texts.each_with_index.map { |text, index| [prompts[kind].call(index.to_s), text, text] }, kind: kind)
      path = File.join(@workdir, "#{kind}.jsonl")

      assert_equal path, kept.save(path)
      assert_equal 0o600, File.stat(path).mode & 0o777
      assert_equal texts.size, File.foreach(path).count

      comparison = kept.compare(path)

      assert_equal [texts.size, 1.0, 1.0], [comparison.size, comparison.score, comparison.earlier_score]
      assert_empty comparison.fixed + comparison.broken
    end
  end

  def test_saves_to_a_new_file_alone
    kept = evaluation([%w(a 1 1)])
    link = File.join(@workdir, 'link')
    File.symlink(File.join(@workdir, 'elsewhere'), link)
    File.write(@path, 'keep')

    {@path => /already exists/, link => /already exists/, File.join(@workdir, 'missing', 'file') => /does not exist/, '' => /non-empty String/, nil => /non-empty String/}.each do |path, message|
      assert_match message, assert_raises(RPEFT::ConfigurationError) { kept.save(path) }.message
    end
    assert_equal 'keep', File.read(@path)
    refute_path_exists File.join(@workdir, 'elsewhere')
  end

  def test_refuses_what_it_cannot_compare
    adapter = evaluation([%w(a 1 1)])
    ollama = evaluation([%w(a 1 1)], kind: :ollama)
    path = ollama.save(@path)

    [
      [adapter, ollama, /cannot be compared, as they are asked in different forms/], [ollama, adapter, /cannot be compared, as they are asked in different forms/],
      [adapter, path, /line 1: an evaluation of a model in Ollama, .* than an adapter/], [adapter, evaluation([%w(b 1 1)]), /no question in common/],
      [adapter, nil, /non-empty String/], [adapter, [], /non-empty String/],
      [adapter, File.join(@workdir, 'missing'), /cannot be read: No such file/], [adapter, @workdir, /cannot be read: Is a directory/]
    ].each do |later, earlier, message|
      assert_match message, assert_raises(RPEFT::ConfigurationError) { later.compare(earlier) }.message
    end
  end

  def test_names_the_line_that_is_no_example
    good = JSON.generate(prompt: 'a', fine_tuned: {text: 'x', new_tokens: nil, cut_off: false})
    surrogate = '"secret\\ud800"'
    {
      '{"prompt":"secret","fine_tuned":{"te' => /line 2: not an example/, '["secret"]' => /line 2: not an example/, "{\"prompt\":\"secret\xFF\"}" => /line 2: not an example/,
      '{"fine_tuned":{"text":"secret"}}' => /line 2: not an example/, '{"prompt":[],"fine_tuned":{"text":"secret"}}' => /line 2: not an example/,
      '{"prompt":[{"role":"user"}],"fine_tuned":{"text":"secret"}}' => /line 2: not an example/, '' => /line 2: not an example/,
      '{"prompt":"secret"}' => /line 2: no answer/, '{"prompt":"a","fine_tuned":"secret"}' => /line 2: no answer/, '{"prompt":"a","fine_tuned":{"text":1,"cut_off":false}}' => /line 2: no answer/,
      '{"prompt":"a","fine_tuned":{"text":"x"}}' => /line 2: no answer/, '{"prompt":"a","fine_tuned":{"text":"x","cut_off":"true"}}' => /line 2: no answer/,
      '{"prompt":"a","fine_tuned":{"text":"x","new_tokens":"3","cut_off":true}}' => /line 2: no answer/,
      '{"prompt":"secret","answer":{"text":"x"}}' => /line 2: an evaluation of a model in Ollama/,
      # Refused by json 3, and let through by those before it.
      %({"prompt":"a","fine_tuned":{"text":#{surrogate},"cut_off":false}}) => /line 2: /, %({"prompt":#{surrogate},"fine_tuned":{"text":"x"}}) => /line 2: /,
      %({"prompt":[{"role":"user","content":#{surrogate}}],"fine_tuned":{"text":"x"}}) => /line 2: /
    }.each do |line, message|
      File.binwrite(@path, "#{good}\n#{line}\n")
      error = assert_refused(message, line) { evaluation([%w(a 1 1)]).compare(@path) }

      refute_includes error.message, 'secret'
    end

    File.write(@path, '')
    assert_refused(/it is empty/) { evaluation([%w(a 1 1)]).compare(@path) }
  end

  # The json gem before 3 lets a lone surrogate through, whichever version is installed here.
  def test_refuses_text_that_is_none
    evaluation([%w(a 1 1)]).save(@path)
    broken = "\xED\xA0\x80"
    [
      {'prompt' => 'a', 'fine_tuned' => {'text' => broken, 'cut_off' => false}}, {'prompt' => broken, 'fine_tuned' => {'text' => '1', 'cut_off' => false}},
      {'prompt' => [{'role' => 'user', 'content' => broken}], 'fine_tuned' => {'text' => '1', 'cut_off' => false}}
    ].each do |content|
      JSON.stub(:parse, content) do
        assert_refused(/line 1: /) { evaluation([%w(a 1 1)]).compare(@path) }
      end
    end
  end

  private

  # Each row is a prompt, the answer expected, and the one given.
  def evaluation(rows, kind: :adapter, **options)
    type = kind == :adapter ? RPEFT::Evaluation : RPEFT::Ollama::Evaluation
    scorer = options.fetch(:scorer, RPEFT::Evaluation::EXACT_MATCH)
    examples = rows.each_with_index.map { |(prompt, expected, text), index|
      answer = RPEFT::Evaluation::Answer.new(text: text, passed: scorer.call(expected, text), new_tokens: 3, cut_off: false)
      baseline = kind == :adapter ? {baseline: answer} : {}
      type::Example.new(number: index + 1, total: rows.size, prompt: prompt, expected: expected, SIDES[kind] => answer, **baseline)
    }
    type.new(examples: examples, **(kind == :adapter ? {} : {temperature: 0.0}), **options)
  end

  def changes(list)
    list.map { |change| [change.example.prompt, change.before.text, change.after.text] }
  end

  def assert_refused(message, note = nil, &block)
    error = assert_raises(RPEFT::ConfigurationError, note, &block)

    assert_match message, error.message, note
    error
  end
end
