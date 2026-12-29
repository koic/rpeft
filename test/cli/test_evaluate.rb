# frozen_string_literal: true

require 'test_helper'
require_relative '../support/ollama_server'

class TestCLIEvaluate < RPEFTTest
  def setup
    super
    @workdir = Dir.mktmpdir('rpeft_test')
    @adapter_dir = File.join(@workdir, 'adapter')
    FileUtils.mkdir_p(@adapter_dir)
    File.write(File.join(@adapter_dir, 'rpeft_metadata.json'), JSON.generate('base_model' => 'fake/base', 'training' => {'dataset_format' => 'instruction'}))
    @dataset = File.join(@workdir, 'test.jsonl')
    File.write(@dataset, "#{JSON.generate(instruction: 'Say yes', output: 'yes')}\n#{JSON.generate(instruction: 'Count', output: 'two')}\n")
  end

  def teardown
    @server&.stop
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_prints_both_scores_and_reports_each_example_as_it_is_done
    status, out, err = evaluate('--max-new-tokens', '32', '--limit', '2')

    assert_equal 0, status
    assert_equal "Base model: 1/2 (50%), 2 cut off by --max-new-tokens 32\nAdapter:    2/2 (100%)\n", out
    assert_equal "Evaluated 1/2\nEvaluated 2/2\n", err

    config = evaluate_config

    assert_equal ['fake/base', @adapter_dir, 32, 2, 'cpu'], config.values_at('model', 'adapter_path', 'max_new_tokens', 'limit', 'device')
  end

  def test_model_overrides_the_base_model_the_adapter_records
    evaluate('--model', 'other/base')

    assert_equal 'other/base', evaluate_config['model']
  end

  def test_says_when_both_models_were_loaded_in_4_bit
    File.write(File.join(@adapter_dir, 'rpeft_metadata.json'), JSON.generate('base_model' => 'fake/base', 'training' => {'quantization' => 'nf4'}))

    _status, out, = evaluate

    assert_includes out, "Both loaded in 4-bit (nf4), as the adapter was trained\n"
  end

  def test_output_writes_every_example_to_a_new_file_only_its_owner_reads
    output = File.join(@workdir, 'answers.jsonl')

    status, out, = evaluate('--output', output)

    assert_equal 0, status
    assert_includes out, "Answers saved to #{output}\n"
    assert_equal 0o600, File.stat(output).mode & 0o777

    lines = File.readlines(output).map { |line| JSON.parse(line) }

    assert_equal([1, 2], lines.map { |line| line['number'] })
    assert_equal({'text' => 'no', 'passed' => false, 'new_tokens' => 256, 'cut_off' => true}, lines.first['baseline'])
  end

  def test_output_refuses_a_file_or_link_already_there_before_evaluating
    taken = File.join(@workdir, 'taken.jsonl')
    File.write(taken, "keep\n")
    link = File.join(@workdir, 'link.jsonl')
    File.symlink(File.join(@workdir, 'elsewhere.jsonl'), link)

    [taken, link].each do |output|
      status, _out, err = evaluate('--output', output)

      assert_equal 1, status
      assert_equal "rpeft: output #{output} already exists; remove it or choose another path\n", err
    end
    assert_equal "keep\n", File.read(taken)
    refute_path_exists File.join(@workdir, 'elsewhere.jsonl')
    assert_empty @backend.calls
  end

  def test_output_refuses_a_path_it_could_not_create_a_file_at_before_evaluating
    file = File.join(@workdir, 'file')
    File.write(file, '')

    {
      File.join(@workdir, 'missing', 'answers.jsonl') => "rpeft: output directory #{File.join(@workdir, 'missing')} does not exist\n",
      File.join(file, 'answers.jsonl') => "rpeft: output directory #{file} does not exist\n",
      '~rpeft_no_such_user/answers.jsonl' => "rpeft: output \"~rpeft_no_such_user/answers.jsonl\" cannot be expanded to a path\n"
    }.each do |output, message|
      status, _out, err = evaluate('--output', output)

      assert_equal [1, message], [status, err], output
    end
    assert_empty @backend.calls
  end

  def test_output_names_a_path_that_cannot_be_checked
    File.stub(:lstat, ->(_path) { raise Errno::EACCES, 'denied' }) do
      status, _out, err = evaluate('--output', File.join(@workdir, 'answers.jsonl'))

      assert_equal 1, status
      assert_includes err, "rpeft: could not check output #{File.join(@workdir, 'answers.jsonl')}: Permission denied"
    end
    assert_empty @backend.calls
  end

  def test_output_is_not_created_when_the_evaluation_fails_before_an_answer
    output = File.join(@workdir, 'answers.jsonl')
    File.write(@dataset, "#{JSON.generate(text: 'no expected answer')}\n")

    status, _out, err = evaluate('--output', output)

    assert_equal 1, status
    assert_match(/text records do not set apart/, err)
    refute_path_exists output
  end

  def test_output_keeps_the_examples_done_before_an_interrupt
    output = File.join(@workdir, 'answers.jsonl')
    err = StringIO.new
    err.define_singleton_method(:puts) do |line|
      line.start_with?('Evaluated 1/') ? raise(Interrupt) : super(line)
    end

    status = RPEFT::CLI.run(['evaluate', '--adapter', @adapter_dir, '--dataset', @dataset, '--device', 'cpu', '--output', output], out: StringIO.new, err: err)

    assert_equal 130, status
    assert_equal([1], File.readlines(output).map { |line| JSON.parse(line)['number'] })
  end

  def test_requires_an_adapter_and_a_dataset
    status, _out, err = run_cli(%w(evaluate))

    assert_equal 2, status
    assert_includes err, '--adapter, --dataset'
    assert_empty @backend.calls
  end

  def test_shows_control_characters_in_error_messages
    RPEFT.backend = FakeBackend.new(error: RPEFT::DatasetError.new("example 1: \e[2Jbad"))

    status, _out, err = evaluate

    assert_equal 1, status
    assert_equal "rpeft: example 1: \\x1B[2Jbad\n", err
  end

  def test_records_the_scores_in_the_adapter
    status, out, = evaluate('--record')

    assert_equal 0, status
    assert_equal "Scores recorded in #{@adapter_dir}\n", out.lines.last
    entry = JSON.parse(File.read(File.join(@adapter_dir, 'rpeft_metadata.json')))['evaluations'].last

    assert_equal [false, 2, 1, 2], [entry.key?('dataset'), *entry.values_at('passed', 'baseline_passed', 'examples')]

    evaluate('--record', '--provenance')

    assert_equal 'test.jsonl', JSON.parse(File.read(File.join(@adapter_dir, 'rpeft_metadata.json')))['evaluations'].last['dataset']

    status, _out, err = evaluate('--provenance')

    assert_equal 2, status
    assert_includes err, '--provenance needs --record'
  end

  def test_records_no_scores_where_they_would_be_lost
    status, _out, err = run_cli(['evaluate', '--adapter', 'someone/adapter', '--dataset', @dataset, '--record'])

    assert_equal [1, "rpeft: --record needs an adapter in a directory of yours, and someone/adapter is on the Hugging Face Hub\n"], [status, err]
    status, _out, err = evaluate_ollama('--record')

    assert_equal 2, status
    assert_includes err, '--record cannot be combined with --ollama'
    assert_empty @backend.calls
  end

  def test_compares_with_an_earlier_evaluation
    earlier = File.join(@workdir, 'earlier.jsonl')
    later = File.join(@workdir, 'later.jsonl')
    evaluate('--output', earlier)
    answer(%w(yes yes), %w(two no))
    status, out, = evaluate('--against', earlier, '--output', later)

    assert_equal 0, status
    assert_equal <<~OUT, out.lines.last(4).join
      Earlier:    2/2 (100%)
      0 fixed, 1 broken
      Broken: 2
      Answers saved to #{later}
    OUT

    _status, out, = evaluate('--against', later, '--fail-if-worse')

    assert_equal "Earlier:    1/2 (50%)\n0 fixed, 0 broken\n", out.lines.last(2).join
  end

  def test_fails_if_worse_once_everything_is_told
    earlier = File.join(@workdir, 'earlier.jsonl')
    later = File.join(@workdir, 'later.jsonl')
    answer(*Array.new(1000) { %w(yes yes) })
    evaluate('--output', earlier)
    answer(*Array.new(975) { %w(yes yes) }, *Array.new(25) { %w(yes no) })
    status, out, err = evaluate('--against', earlier, '--fail-if-worse', '--output', later)

    assert_equal 3, status
    assert_includes out, "Broken: #{(976..995).to_a.join(', ')} and 5 more\nAnswers saved to #{later}\n"
    assert_equal "rpeft: the score fell from 1000/1000 to 975/1000\n", err.lines.last
    assert_equal 1000, File.foreach(later).count

    status, _out, err = evaluate('--against', later, '--fail-if-worse')

    assert_equal 0, status, err
  end

  def test_leaves_out_the_questions_that_only_one_evaluation_holds
    earlier = File.join(@workdir, 'earlier.jsonl')
    answer(%w(yes no), %w(two two), %w(gone gone))
    evaluate('--output', earlier)
    File.write(earlier, File.read(earlier).sub('prompt 3', 'another prompt'))
    answer(%w(yes yes), %w(two two), %w(new no), %w(newer no))
    status, out, = evaluate('--against', earlier, '--fail-if-worse')

    assert_equal 0, status
    assert_includes out, "Earlier:    1/2 (50%), now 2/2 (100%) on the same questions; 2 new and 1 gone are left out\n1 fixed, 0 broken\n"
  end

  def test_refuses_a_wrong_earlier_evaluation_before_evaluating
    earlier = File.join(@workdir, "a\nEarlier:\t\e[2J.jsonl")
    shown = "#{@workdir}/a\\nEarlier:\\t\\e[2J.jsonl"
    status, _out, err = evaluate('--against', earlier, '--fail-if-worse')

    assert_equal 1, status
    assert_equal 1, err.lines.size, err
    assert_includes err, shown

    File.write(earlier, "{}\n")
    status, _out, err = evaluate('--against', earlier)

    assert_equal [1, "rpeft: #{shown}, line 1: not an example of an evaluation, or not a whole one\n"], [status, err]

    status, _out, err = evaluate('--fail-if-worse')

    assert_equal 2, status
    assert_includes err, '--fail-if-worse needs --against'
    assert_empty @backend.calls
  end

  def test_shows_a_path_on_one_line
    _status, out, = evaluate('--output', File.join(@workdir, "a\nAdapter:\t\e[2J"))

    assert_equal "Answers saved to #{@workdir}/a\\nAdapter:\\t\\e[2J\n", out.lines.last

    _status, _out, err = evaluate('--output', File.join(@workdir, "a\nAdapter:\t\e[2J"))

    assert_equal "rpeft: output #{@workdir}/a\\nAdapter:\\t\\e[2J already exists; remove it or choose another path\n", err
  end

  def test_compares_two_evaluations_of_ollama
    earlier = File.join(@workdir, 'earlier.jsonl')
    evaluate_ollama('--output', earlier, answers: %w(yes two))
    status, out, err = evaluate_ollama('--against', earlier, '--fail-if-worse', answers: %w(yes 2))

    assert_equal 3, status
    assert_equal "Ollama:     1/2 (50%)\nEarlier:    2/2 (100%)\n0 fixed, 1 broken\nBroken: 2\n", out
    assert_includes err, 'the score fell from 2/2 to 1/2'

    status, _out, err = evaluate('--against', earlier)

    assert_equal 1, status
    assert_includes err, 'cannot be compared'
    assert_empty @backend.calls
  end

  def test_scores_a_model_as_ollama_runs_it
    output = File.join(@workdir, 'answers.jsonl')
    status, out, err = evaluate_ollama('--max-new-tokens', '32', '--output', output, answers: ['yes', {'text' => 'one', 'done_reason' => 'length'}])

    assert_equal 0, status
    assert_equal "Ollama:     1/2 (50%), 1 cut off by --max-new-tokens 32\nAnswers saved to #{output}\n", out
    assert_equal "Evaluated 1/2\nEvaluated 2/2\n", err
    assert_equal({'num_predict' => 32}, @server.questions.first.body['options'])
    assert_empty @backend.calls

    first = JSON.parse(File.readlines(output).first)

    assert_equal %w(number total prompt expected answer), first.keys
    assert_equal({'text' => 'yes', 'passed' => true, 'new_tokens' => 3, 'cut_off' => false}, first['answer'])
  end

  def test_limits_the_examples_ollama_is_asked
    _status, out, = evaluate_ollama('--limit', '1', answers: %w(yes))

    assert_equal "Ollama:     1/1 (100%)\n", out
  end

  def test_says_when_a_model_in_ollama_samples_its_answers
    sampled = "The model samples its answers, so another evaluation may give another score.\n"
    registered_before = "Register it again with RPEFT 0.18.1 or later to have the most likely ones.\n"

    {'num_ctx 4096' => "#{sampled}#{registered_before}", "temperature 0.8\nseed 42" => sampled}.each do |parameters, note|
      _status, out, = evaluate_ollama(answers: %w(yes two), show: {'template' => '{{ .Prompt }}', 'parameters' => parameters})

      assert_equal "Ollama:     2/2 (100%)\n#{note}", out
    end
  end

  def test_refuses_the_options_of_an_adapter_with_ollama
    {
      ['--adapter', @adapter_dir] => '--ollama cannot be combined with --adapter',
      %w(--model fake/base) => '--model cannot be combined with --ollama', %w(--device cpu) => '--device cannot be combined with --ollama'
    }.each do |options, message|
      status, _out, err = evaluate_ollama(*options)

      assert_equal 2, status
      assert_includes err, message
      assert_empty @server.requests
    end

    status, _out, err = run_cli(%w(evaluate --ollama support))

    assert_equal 2, status
    assert_includes err, 'missing required option(s): --dataset'
  end

  def test_shows_control_characters_in_an_error_of_ollama
    status, out, err = evaluate_ollama(answers: [[500, {'error' => "\e[2Jbad"}]])

    assert_equal [1, ''], [status, out]
    assert_equal "rpeft: example 1: \\x1B[2Jbad\n", err
  end

  def test_sets_in_the_further_lines_of_a_wrong_option
    _status, _out, err = run_cli(['evaluate', "--no-such\nrpeft: done"])

    assert_equal ['  rpeft: done'], err.lines(chomp: true).grep(/rpeft: done/)
  end

  def test_sets_in_the_further_lines_of_an_error
    File.write(File.join(@adapter_dir, 'adapter_config.json'), JSON.generate(init_lora_weights: "pissa\nAdapter:    2/2 (100%)\r\nAdapter:    2/2 (100%)\u2028Adapter:"))

    status, out, err = evaluate

    assert_equal [1, ''], [status, out]
    assert_equal ['rpeft: '], err.lines.map { |line| line[/\A(?:  |rpeft: )/] }.uniq - ['  ']
  end

  private

  # What the adapter answers: each an answer expected and the one given.
  def answer(*rows)
    examples = rows.map { |expected, given| {'expected' => expected, 'fine_tuned' => given, 'baseline' => 'no'} }
    RPEFT.backend = @backend = FakeBackend.new(responses: {evaluate_examples: examples})
  end

  def evaluate_ollama(*options, **server)
    @server&.stop
    @server = OllamaServer.new(**server)
    env = save_env('OLLAMA_HOST')
    ENV['OLLAMA_HOST'] = @server.host

    run_cli(['evaluate', '--ollama', 'support', '--dataset', @dataset, *options])
  ensure
    restore_env(env)
  end

  def evaluate(*options)
    run_cli(['evaluate', '--adapter', @adapter_dir, '--dataset', @dataset, '--device', 'cpu', *options])
  end

  def evaluate_config
    @backend.calls.reverse.find { |name, _| name == :evaluate }.last
  end
end
