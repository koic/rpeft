# frozen_string_literal: true

require 'test_helper'

# What an adapter tells of where it comes from, and what sets two apart.
class TestLoRAProvenance < RPEFTTest
  FORMATS = {
    text: [{text: 'one'}, {text: 'two'}], instruction: [{instruction: 'one', output: '1'}, {instruction: 'two', output: '2'}],
    messages: Array.new(2) { |i| {messages: [{role: 'user', content: "q#{i}"}, {role: 'assistant', content: 'a'}]} }
  }.freeze

  def setup
    super
    @workdir = File.realpath(Dir.mktmpdir('rpeft_test'))
  end

  def teardown
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_records_the_data_and_the_version_of_the_base_model
    FORMATS.each do |format, records|
      path = write("#{format}.jsonl", records)
      adapter = train(path, name: format, eval_dataset: write("#{format}-test.jsonl", records.first(1)))
      training = saved(adapter)['training']

      assert_equal [sha256(path), 4, "#{format}-test.jsonl", sha256(File.join(@workdir, "#{format}-test.jsonl")), []],
                   training.values_at('dataset_sha256', 'examples', 'eval_dataset', 'eval_dataset_sha256', 'earlier_runs')
      assert_equal FakeBackend::REVISION, saved(adapter)['base_model_revision']
    end
  end

  # The directory of an adapter is handed over in ways nobody here sees, and the name of a file may be that of a customer.
  def test_names_no_data_unless_asked
    secret = write('acme-customers.jsonl', FORMATS[:instruction])
    test = write('acme-test.jsonl', FORMATS[:instruction])
    named = train(secret, name: 'named', eval_dataset: test)
    plain = train(secret, name: 'plain', eval_dataset: test, provenance: false)
    further = named.train(dataset: secret, eval_dataset: test, output_dir: File.join(@workdir, 'further'))
    search = RPEFT::LoRA.search(model: 'fake/model', dataset: secret, eval_dataset: test, grid: {rank: [2, 4]}, device: :cpu, output_dir: File.join(@workdir, 'search'))

    [plain, further, search.adapter].each do |adapter|
      Dir.glob(File.join(adapter.path, '**', '*')).select { |file| File.file?(file) }.each do |file|
        refute_match(/acme|#{sha256(secret)}|#{sha256(test)}/, File.read(file), file)
      end
      refute_match(/acme|sha256/, JSON.generate(adapter.metadata))
    end
    sent = @backend.calls.filter_map { |name, config| config['provenance'] if name == :train_lora }.drop(1)

    refute_match(/acme|sha256/, JSON.generate(sent), 'the backend keeps it in the checkpoints')
    assert_equal [4, [3, 4]], [plain.metadata.dig('training', 'examples'), further.metadata.dig('training', 'earlier_runs').first.values_at('epochs', 'examples')]
    assert_match(/provenance must be true or false/, assert_raises(RPEFT::ConfigurationError) { train(secret, provenance: nil) }.message)
  end

  def test_records_the_digest_of_records_given_in_ruby
    first = train(FORMATS[:instruction], eval_split: 0.5).metadata['training']

    assert_equal [nil, Digest::SHA256.hexdigest(FORMATS[:instruction].map { |record| "#{JSON.generate(record)}\n" }.join), nil, nil],
                 first.values_at('dataset', 'dataset_sha256', 'eval_dataset', 'eval_dataset_sha256')
  end

  # An instruction dataset keeps the records it read, and the others are read by the backend at every run.
  def test_a_dataset_used_again_has_the_digest_of_what_it_trains_on
    FORMATS.each do |format, records|
      path = write("#{format}.jsonl", records)
      before = sha256(path)
      dataset = RPEFT::Dataset.new(path)
      train(dataset, name: "#{format}-1")
      File.write(path, "#{JSON.generate(records.last)}\n")
      expected = format == :instruction ? before : sha256(path)

      assert_equal expected, train(dataset, name: "#{format}-2").metadata.dig('training', 'dataset_sha256'), format

      search = RPEFT::LoRA.search(model: 'fake/model', dataset: dataset, eval_split: 0.5, grid: {rank: [2, 4]}, provenance: true, device: :cpu, output_dir: File.join(@workdir, "#{format}-search"))

      assert_equal [expected] * 2, search.trials.map { |trial| trial.metadata.dig('training', 'dataset_sha256') }, format
    ensure
      dataset&.discard
    end
  end

  def test_what_a_limit_leaves_out_counts_for_the_digest_and_is_not_read_otherwise
    path = write('limited.jsonl', FORMATS[:instruction].first(1))
    File.binwrite(path, "#{File.binread(path)}not json\n\xFF\xFE\n{}")
    dataset = RPEFT::Dataset.coerce(path, limit: 1)

    assert_equal sha256(path), dataset.sha256
    assert_equal 1, File.foreach(dataset.path).count
  ensure
    dataset&.discard
  end

  def test_reads_what_follows_the_limit_only_for_the_digest
    path = write('growing.jsonl', FORMATS[:instruction])
    whole = RPEFT::Dataset.coerce(path)
    limited = RPEFT::Dataset.coerce(path, limit: 1)
    changed = RPEFT::Dataset.coerce(path, limit: 1)
    before = sha256(path)
    copies = Array.new(2) { |index| limited.copy_to(File.join(@workdir, "copy-#{index}").tap { |dir| Dir.mkdir(dir) }) }

    assert_equal [before] * 4, [*copies, limited, limited].map(&:sha256)

    File.write(path, "more\n", mode: 'a')

    assert_equal before, whole.sha256, 'what was trained on'
    assert_match(/has changed since it was read/, assert_raises(RPEFT::DatasetError) { changed.sha256 }.message)
  ensure
    [whole, limited, changed].compact.each(&:discard)
  end

  # The backend reads a text file itself, after it has loaded the model.
  def test_claims_no_digest_of_data_that_changed_meanwhile
    path = write('text.jsonl', FORMATS[:text])
    test = write('test.jsonl', FORMATS[:text])
    training = train(path, eval_dataset: test) { File.write(path, "\n", mode: 'a') }.metadata['training']

    assert_equal ['text.jsonl', false, sha256(test)], [training['dataset'], training.key?('dataset_sha256'), training['eval_dataset_sha256']]

    training = train(path, name: 'gone', eval_dataset: test) { FileUtils.rm_f(test) }.metadata['training']

    assert_equal [sha256(path), false], [training['dataset_sha256'], training.key?('eval_dataset_sha256')]
  end

  # As for a run resumed from a checkpoint made with something else.
  def test_claims_nothing_the_backend_does_not_vouch_for
    adapter = train(FORMATS[:text], name: 'whole', eval_dataset: FORMATS[:text])
    result = @backend.train_lora(@backend.calls.last.last).merge('unknown_provenance' => %w(base_model_revision dataset_sha256 earlier_runs eval_dataset_sha256))
    RPEFT.backend = FakeBackend.new(responses: {train_lora: result})
    resumed = train(FORMATS[:text], name: 'resumed', eval_dataset: FORMATS[:text])

    assert_includes adapter.metadata['training'], 'dataset_sha256'
    refute_includes resumed.metadata, 'base_model_revision'
    refute_includes resumed.metadata['training'], 'dataset_sha256'
    refute_includes resumed.metadata['training'], 'eval_dataset_sha256'
    assert_nil resumed.metadata['training'].fetch('earlier_runs')

    RPEFT.backend = @backend
    runs = resumed.train(provenance: true, dataset: FORMATS[:text], output_dir: File.join(@workdir, 'further')).metadata.dig('training', 'earlier_runs')

    assert_equal [{}, false], [runs.first, runs.last.key?('dataset_sha256')]
    assert_equal 2, runs.size
  end

  def test_an_adapter_trained_further_lists_the_runs_before
    first = train(write('first.jsonl', FORMATS[:text]), epochs: 7)
    second = trainable(first.train(provenance: true, dataset: write('second.jsonl', FORMATS[:text].first(1)), epochs: 2, output_dir: File.join(@workdir, 'second')))
    third = second.train(provenance: true, dataset: FORMATS[:text], output_dir: File.join(@workdir, 'third'))
    runs = third.metadata.dig('training', 'earlier_runs')

    assert_equal([['first.jsonl', 7, 4], ['second.jsonl', 2, 4]], runs.map { |run| run.values_at('dataset', 'epochs', 'examples') })
    assert_equal first.metadata['training']['dataset_sha256'], runs.first['dataset_sha256']
    assert_equal([first, second].map { |adapter| adapter.metadata.values_at('created_at', 'base_model', 'base_model_revision', 'rpeft_version') },
                 runs.map { |run| run.values_at('created_at', 'base_model', 'base_model_revision', 'rpeft_version') })
    refute_includes runs.first, 'history'
    assert_equal runs, @backend.calls.last.last.dig('provenance', 'earlier_runs')
  end

  def test_an_earlier_run_that_is_not_recorded_still_shows
    plain = adapter_with(nil, base_model: 'fake/model')
    continued = adapter_with({'base_model' => 'fake/model', 'training' => {'continued' => true, 'dataset' => 'b.jsonl'}})
    older = adapter_with({'base_model' => 'fake/model', 'training' => {'continued' => false, 'dataset' => 'a.jsonl'}})

    assert_equal [{}], RPEFT::LoRA::Provenance.earlier_runs(plain, data: true).uniq
    assert_equal [{}, {'base_model' => 'fake/model', 'dataset' => 'b.jsonl'}], RPEFT::LoRA::Provenance.earlier_runs(continued, data: true)
    assert_equal [{'base_model' => 'fake/model', 'dataset' => 'a.jsonl'}], RPEFT::LoRA::Provenance.earlier_runs(older, data: true)
  end

  # A download of an upload that left them out, or of a run resumed another way than it was started.
  def test_runs_left_out_of_an_upload_are_unknown_rather_than_none
    {[] => [], [{'epochs' => 3}] => nil, nil => nil}.each do |runs, expected|
      adapter = adapter_with({'base_model' => 'a/b', 'training' => {'continued' => false, 'dataset' => 'a.jsonl', 'earlier_runs' => runs}})
      FileUtils.rm_rf(copy = File.join(@workdir, 'copy'))
      @backend.stub(:push_to_hub, ->(config) { FileUtils.cp_r(config['path'], copy).then { {'url' => 'url'} } }) do
        adapter.push_to_hub('me/adapter')
      end
      downloaded = RPEFT::LoRA::Adapter.load(copy)

      assert_equal expected, downloaded.metadata['training'].fetch('earlier_runs')
      assert_equal !expected.nil?, RPEFT::LoRA::Provenance.values(downloaded).key?('earlier_runs')
      assert_equal expected ? 1 : 2, RPEFT::LoRA::Provenance.earlier_runs(downloaded).size, 'one that is unknown stands for those before'
    end
  end

  def test_runs_beyond_the_most_kept_are_marked_as_unknown
    kept = lambda do |count|
      runs = Array.new(count) { |index| {'epochs' => index} }
      RPEFT::LoRA::Provenance.earlier_runs(adapter_with({'training' => {'epochs' => count, 'earlier_runs' => runs}})).map { |run| run['epochs'] }
    end

    assert_equal (0..99).to_a, kept.call(99)
    assert_equal [nil, *2..100], kept.call(100)
  end

  def test_an_earlier_run_names_the_base_model_it_had_and_no_path
    given = adapter_with({'base_model' => 'first/model', 'training' => {}}, base_model: 'second/model')
    local = adapter_with({'base_model' => '/home/me/model', 'training' => {}})

    assert_equal 'first/model', RPEFT::LoRA::Provenance.earlier_runs(given, data: true).last['base_model']
    assert_equal({'base_model' => nil}, RPEFT::LoRA::Provenance.earlier_runs(local, data: true).last)
  end

  # The metadata of an adapter from the Hub may hold anything, and the runs go into an adapter that may be pushed.
  def test_takes_only_plain_values_of_earlier_runs
    hostile = {
      'dataset' => '/home/me/private/train.jsonl', 'eval_dataset' => 'C:\\me\\test.jsonl', 'seed' => {'a' => 1}, 'epochs' => [1], 'dataset_sha256' => 'x' * 5000,
      'history' => [1], 'token' => 'secret', 'learning_rate' => 0.1
    }
    adapter = adapter_with({'training' => hostile.merge('earlier_runs' => [*Array.new(200) { 7 }, hostile.merge('dataset' => '../a/b.jsonl')])})
    runs = RPEFT::LoRA::Provenance.earlier_runs(adapter, data: true)

    assert_equal 100, runs.size
    assert_equal [{}, 'b.jsonl', 'train.jsonl'], [runs.first, runs[-2]['dataset'], runs[-1]['dataset']]
    assert_equal %w(dataset dataset_sha256 eval_dataset learning_rate), runs.last.keys.sort
    assert_equal ['test.jsonl', 1000], [runs.last['eval_dataset'], runs.last['dataset_sha256'].size]
    assert_equal [{}], RPEFT::LoRA::Provenance.earlier_runs(adapter_with({'training' => {'earlier_runs' => 'x'}}), data: true).first(1)
  end

  def test_tells_the_differences_by_their_names
    first = train(write('a.jsonl', FORMATS[:text]), name: 'a', epochs: 3)
    second = train(write('b.jsonl', FORMATS[:text].first(1)), name: 'b', epochs: 10)
    digests = [first, second].map { |adapter| adapter.metadata.dig('training', 'dataset_sha256') }

    assert_equal({'dataset' => %w(a.jsonl b.jsonl), 'dataset_sha256' => digests, 'epochs' => [3, 10], 'completed_epochs' => [3, 10]}, second.differences(first))
    assert_empty first.differences(first)
    assert_match(/earlier must be an RPEFT::LoRA::Adapter, got String/, assert_raises(RPEFT::ConfigurationError) { first.differences('a') }.message)
  end

  def test_what_one_adapter_does_not_record_is_nil
    now = adapter_with({'base_model' => 'a/b', 'lora' => {'rank' => 8, 'target_modules' => %w(q v)}, 'training' => {'dataset_sha256' => 'x', 'eval_split' => nil, 'earlier_runs' => []}})
    older = adapter_with({'base_model' => 'a/b', 'lora' => {'rank' => 8, 'target_modules' => %w(v q)}, 'training' => {'continued' => false}})

    assert_equal({'dataset_sha256' => [nil, 'x'], 'eval_split' => [nil, nil]}, now.differences(older))

    plain = adapter_with(nil, base_model: 'other/base')

    assert_equal({'base_model' => %w(peft/base a/b), 'rank' => [4, 8], 'alpha' => [8, nil], 'dataset_sha256' => [nil, 'x'], 'eval_split' => [nil, nil], 'earlier_runs' => [nil, []]}, now.differences(plain))
  end

  private

  def train(dataset, name: 'adapter', provenance: true, **options, &block)
    trainable(RPEFT::LoRA.train(model: 'fake/model', dataset: dataset, output_dir: File.join(@workdir, name.to_s), device: :cpu, provenance: provenance, **options, &block))
  end

  # With the config PEFT saves, which going on from an adapter needs.
  def trainable(adapter)
    File.write(File.join(adapter.path, 'adapter_config.json'), JSON.generate('peft_type' => 'LORA'))
    adapter
  end

  # With this metadata, or none but PEFT's config.
  def adapter_with(metadata, **options)
    dir = Dir.mktmpdir('adapter', @workdir)
    config = {'peft_type' => 'LORA', 'base_model_name_or_path' => 'peft/base', 'r' => 4, 'lora_alpha' => 8, 'target_modules' => %w(q v)}
    File.write(File.join(dir, 'adapter_config.json'), JSON.generate(config))
    File.write(File.join(dir, 'rpeft_metadata.json'), JSON.generate(metadata)) if metadata
    RPEFT::LoRA::Adapter.load(dir, **options)
  end

  def saved(adapter)
    JSON.parse(File.read(File.join(adapter.path, 'rpeft_metadata.json')))
  end

  def write(name, records)
    path = File.join(@workdir, name)
    File.write(path, records.map { |record| "#{JSON.generate(record)}\n" }.join)
    path
  end

  def sha256(path)
    Digest::SHA256.file(path).hexdigest
  end
end
