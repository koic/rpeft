# frozen_string_literal: true

require 'test_helper'

# Adapter#evaluate with record: true.
class TestLoRAEvaluationRecord < RPEFTTest
  RECORDS = [{instruction: 'Say yes', output: 'yes'}, {instruction: 'Count', output: 'two'}].freeze
  METADATA = {'base_model' => 'fake/base', 'unknown' => {'kept' => 1.5}, 'training' => {'dataset_format' => 'instruction', 'history' => [{'step' => 1}]}}.freeze

  def setup
    super
    @workdir = File.realpath(Dir.mktmpdir('rpeft_test'))
    @dir = File.join(@workdir, 'adapter')
    Dir.mkdir(@dir)
    @file = File.join(@dir, 'rpeft_metadata.json')
    File.write(@file, JSON.generate(METADATA))
    File.write(File.join(@dir, 'adapter_model.safetensors'), 'weights')
    File.write(File.join(@dir, 'adapter_config.json'), '{}')
    @dataset = File.join(@workdir, 'test.jsonl')
    File.write(@dataset, RECORDS.map { |record| "#{JSON.generate(record)}\n" }.join)
  end

  def teardown
    FileUtils.chmod(0o700, @dir)
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_adds_the_scores_and_what_they_were_measured_on
    File.chmod(0o640, @file)
    adapter = load
    evaluation = adapter.evaluate(@dataset, record: true, provenance: true)
    entry = {
      'rpeft_version' => RPEFT::VERSION, 'base_model' => 'fake/base', 'base_model_revision' => FakeBackend::REVISION, 'dataset' => 'test.jsonl',
      'dataset_sha256' => Digest::SHA256.file(@dataset).hexdigest, 'examples' => 2, 'passed' => 2, 'baseline_passed' => 1, 'scorer' => 'exact match',
      'max_new_tokens' => 256, 'limit' => nil
    }

    assert_equal 2, evaluation.size
    assert_equal entry, recorded.last.except('evaluated_at')
    assert_in_delta Time.now.to_f, Time.iso8601(recorded.last['evaluated_at']).to_f, 60
    assert_equal METADATA, saved.except('evaluations')
    assert_equal saved, adapter.metadata
    assert_equal 0o640, File.stat(@file).mode & 0o777

    adapter.evaluate(RECORDS, record: true, provenance: true, limit: 1, max_new_tokens: 7, scorer: ->(_, _) { false })

    assert_equal [entry, [nil, 0, 0, 'custom', 7, 1]], [recorded.first.except('evaluated_at'), recorded.last.values_at('dataset', 'passed', 'baseline_passed', 'scorer', 'max_new_tokens', 'limit')]
    assert_equal 2, recorded.size
    assert_equal %w(adapter_config.json adapter_model.safetensors rpeft_metadata.json), Dir.children(@dir).sort
  end

  def test_names_no_dataset_unless_asked
    adapter = load
    adapter.evaluate(@dataset, record: true)

    assert_empty recorded.last.keys & %w(dataset dataset_sha256)
    assert_equal [2, 2], recorded.last.values_at('passed', 'examples')
    refute_match(/test\.jsonl|sha256/, File.read(@file))

    before = File.read(@file)

    assert_match(/give both/, assert_raises(RPEFT::ConfigurationError) { adapter.evaluate(@dataset, provenance: true) }.message)
    assert_raises(RPEFT::ConfigurationError) do
      adapter.evaluate(@dataset, record: true, provenance: nil)
    end
    assert_equal before, File.read(@file)
  end

  # The backend reads messages itself, and may have read another version.
  def test_claims_no_digest_of_a_dataset_that_changed_meanwhile
    File.write(@file, JSON.generate(METADATA.merge('training' => {'dataset_format' => 'messages'})))
    File.write(@dataset, "#{JSON.generate(messages: [{role: 'user', content: 'a'}, {role: 'assistant', content: 'b'}])}\n")
    load.evaluate(@dataset, record: true, provenance: true) do
      File.write(@dataset, "\n", mode: 'a')
    end

    assert_equal ['test.jsonl', false], [recorded.last['dataset'], recorded.last.key?('dataset_sha256')]
  end

  def test_names_the_base_model_evaluated_with_unless_it_is_a_directory
    load(base_model: 'other/base').evaluate(@dataset, record: true)
    load(base_model: @workdir).evaluate(@dataset, record: true)

    assert_equal(['other/base', nil], recorded.map { |entry| entry.fetch('base_model') })
    refute_includes File.read(@file), @workdir
  end

  def test_records_nothing_unless_asked_nor_when_the_evaluation_ends_early
    before = File.read(@file)
    load.evaluate(@dataset)
    [ArgumentError, Interrupt].each do |error|
      assert_raises(error) do
        load.evaluate(@dataset, record: true) { raise error }
      end
    end

    assert_equal before, File.read(@file)
    assert_raises(RPEFT::ConfigurationError) { load.evaluate(@dataset, record: 'yes') }
  end

  def test_refuses_what_it_could_not_record_in_before_evaluating
    elsewhere = File.join(@workdir, 'credentials.json')
    File.write(elsewhere, JSON.generate(METADATA.merge('token' => 'secret')))
    {
      /not a regular file/ => -> { File.symlink(elsewhere, @file) }, /is a hard link/ => -> { File.link(elsewhere, @file) },
      /holds no rpeft_metadata.json, which RPEFT writes/ => -> {}, /evaluations that are not an Array/ => -> { File.write(@file, JSON.generate(METADATA.merge('evaluations' => 'x'))) }
    }.each do |message, prepare|
      adapter = load
      File.delete(@file)
      prepare.call
      before = File.exist?(@file) && File.read(@file)

      assert_refused(message, adapter)
      assert_equal before, File.exist?(@file) && File.read(@file)
      FileUtils.rm_f(@file)
      File.write(@file, JSON.generate(METADATA))
    end

    dangling = load
    File.delete(@file)
    File.symlink(File.join(@workdir, 'nowhere'), @file)

    assert_refused(/not a regular file/, dangling)
    refute_includes @backend.calls.map(&:first), :evaluate
  end

  def test_refuses_a_file_or_a_directory_it_cannot_write_to
    skip 'root writes anywhere' if Process.uid.zero?

    File.chmod(0o444, @file)

    assert_refused(/rpeft_metadata.json cannot be written to/, load)
    refute_includes saved, 'evaluations'

    File.chmod(0o500, @dir)

    assert_refused(/adapter cannot be written to/, load)
    refute_includes @backend.calls.map(&:first), :evaluate
  end

  # As by a training that ended meanwhile.
  def test_gives_no_scores_to_an_adapter_put_in_the_place_of_the_one_evaluated
    {
      'rpeft_metadata.json' => JSON.generate(METADATA.merge('created_at' => 'later')), 'adapter_model.safetensors' => 'others!', 'adapter_config.json' => '{"lora_alpha":1}'
    }.each do |name, content|
      file = File.join(@dir, name)
      former = File.read(file)
      assert_refused(/holds another adapter than the one evaluated/, load) do
        File.write("#{file}.new", content)
        File.rename("#{file}.new", file)
      end

      refute_includes saved, 'evaluations', name
      File.write(file, former)
    end
  end

  def test_leaves_a_link_alone_that_came_meanwhile
    elsewhere = File.join(@workdir, 'credentials.json')
    File.write(elsewhere, File.read(@file))
    assert_refused(/not a regular file/, load) do
      File.delete(@file)
      File.symlink(elsewhere, @file)
    end

    assert File.symlink?(@file)
    refute_includes File.read(elsewhere), 'evaluations'
  ensure
    FileUtils.rm_f(@file)
  end

  def test_two_evaluations_that_end_together_are_both_recorded
    records = Array.new(2) { RPEFT::LoRA::EvaluationRecord.new(@dir) }
    before_replacing = Queue.new
    slow = records.first
    slow.define_singleton_method(:replace) do |*arguments|
      before_replacing << true
      sleep 0.2
      super(*arguments)
    end
    first = Thread.new { slow.add({'number' => 1}) }
    before_replacing.pop
    records.last.add({'number' => 2})
    first.join

    assert_equal([1, 2], recorded.map { |entry| entry['number'] })
  end

  def test_leaves_nothing_behind_when_it_cannot_replace_the_file
    before = File.read(@file)
    File.stub(:rename, ->(*) { raise Errno::ENOSPC }) do
      assert_refused(/cannot be recorded in .*No space left/, load)
    end

    assert_equal before, File.read(@file)
    assert_equal 3, Dir.children(@dir).size
  end

  private

  def load(**options)
    RPEFT::LoRA::Adapter.load(@dir, **options)
  end

  def saved
    JSON.parse(File.read(@file))
  end

  def recorded
    saved.fetch('evaluations')
  end

  def assert_refused(message, adapter, &block)
    assert_match message, assert_raises(RPEFT::ConfigurationError) { adapter.evaluate(@dataset, record: true, &block) }.message
  end
end
