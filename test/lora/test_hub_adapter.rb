# frozen_string_literal: true

require 'test_helper'
require 'open3'
require 'rbconfig'

class TestLoRAHubAdapter < RPEFTTest
  def setup
    super
    @workdir = File.realpath(Dir.mktmpdir('rpeft_test'))
  end

  def teardown
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_loads_an_adapter_by_its_id
    adapter = load_adapter
    _name, config = @backend.calls.first

    assert_equal ['someone/ruby-lora', nil], config.values_at('repo_id', 'revision')
    assert_equal config['output_dir'], adapter.path
    assert_equal 'hub/base', adapter.base_model
    assert_equal 8, adapter.rank
  end

  def test_sends_the_revision
    load_adapter(revision: '3f2a9c1')

    assert_equal '3f2a9c1', @backend.calls.first.last['revision']
  end

  def test_a_directory_of_that_name_wins
    write_adapter('someone/ruby-lora', 'base_model' => 'local/base')

    in_workdir do
      assert_equal 'local/base', load_adapter.base_model
    end
    assert_empty @backend.calls
  end

  def test_a_name_whose_first_part_is_here_is_a_mistyped_path
    FileUtils.mkdir_p(File.join(@workdir, 'someone'))

    error = in_workdir { assert_raises(RPEFT::ModelLoadError) { load_adapter } }

    assert_match(/is not a LoRA adapter directory/, error.message)
    assert_empty @backend.calls
  end

  def test_paths_never_reach_the_hub
    ['./someone/ruby-lora', '/someone/ruby-lora', 'ruby-lora', 'a/b/c', '../b', '~/ruby-lora'].each do |path|
      assert_raises(RPEFT::ModelLoadError, path) { RPEFT::LoRA::Adapter.load(path) }
    end
    assert_empty @backend.calls
  end

  def test_refuses_a_revision_that_would_be_ignored_or_is_none
    write_adapter('adapter', 'base_model' => 'local/base')

    error = assert_raises(RPEFT::ConfigurationError) { RPEFT::LoRA::Adapter.load(File.join(@workdir, 'adapter'), revision: 'main') }
    assert_match(/revision is for an adapter on the Hugging Face Hub/, error.message)
    ['', 1].each do |revision|
      assert_raises(RPEFT::ConfigurationError) { load_adapter(revision: revision) }
    end
    assert_empty @backend.calls
  end

  def test_refuses_what_is_not_plain_lora
    {{'peft_type' => 'LOHA'} => /peft_type is "LOHA"/, {'peft_type' => nil} => /peft_type is nil/,
     {'megatron_config' => {'a' => 1}} => /megatron_config/}.each do |config, message|
      serve(config: config)

      assert_match(message, assert_raises(RPEFT::ModelLoadError) { load_adapter }.message)
      assert_download_removed
    end
  end

  def test_refuses_a_base_model_that_is_a_path
    ['/Users/someone/base', './base', '../base', 'a/b/c'].each do |base|
      serve(config: {'base_model_name_or_path' => base}, metadata: {'base_model' => base})

      assert_match(/names the base model .* which is a path/, assert_raises(RPEFT::ModelLoadError) { load_adapter }.message)
      assert_equal 'my/base', load_adapter(base_model: 'my/base').base_model
    end
  end

  def test_refuses_a_base_model_that_is_a_directory_here
    FileUtils.mkdir_p(File.join(@workdir, 'hub/base'))

    in_workdir { assert_raises(RPEFT::ModelLoadError) { load_adapter } }
  end

  def test_refuses_two_base_models
    serve(metadata: {'base_model' => 'other/base'})

    error = assert_raises(RPEFT::ModelLoadError) { load_adapter }

    assert_includes error.message, 'names two base models, "other/base" and "hub/base"'
    assert_equal 'my/base', load_adapter(base_model: 'my/base').base_model
  end

  def test_refuses_an_unknown_quantization_as_it_loads
    serve(metadata: {'training' => {'quantization' => 'int2'}})

    assert_match(/unknown quantization/, assert_raises(RPEFT::ModelLoadError) { load_adapter }.message)
    assert_download_removed
  end

  def test_loads_an_adapter_made_with_plain_peft
    serve(metadata: nil)

    assert_equal 'hub/base', load_adapter.base_model
  end

  def test_refuses_a_base_model_that_became_a_directory_here
    adapter = load_adapter
    own = load_adapter(base_model: 'hub/base')
    FileUtils.mkdir_p(File.join(@workdir, 'hub/base'))

    in_workdir do
      [-> { adapter.generate('hi') }, -> { adapter.chat([{role: 'user', content: 'hi'}]) }, -> { adapter.open }, -> { adapter.merge },
       -> { adapter.evaluate([{instruction: 'hi', output: 'hi'}]) }].each do |use|
        assert_match(/a directory of that name is here/, assert_raises(RPEFT::ModelLoadError, &use).message)
      end
      assert_equal 'fake completion', own.generate('hi')
    end
  end

  def test_save_keeps_the_adapter
    adapter = load_adapter
    downloaded = adapter.path
    adapter.save(File.join(@workdir, 'kept'))

    refute_path_exists downloaded
    assert_equal 'weights', File.read(File.join(@workdir, 'kept', 'adapter_model.safetensors'))
  end

  def test_a_failed_download_leaves_nothing
    RPEFT.backend = @backend = FakeBackend.new(error: RPEFT::HubError.new('no network'))
    downloads = -> { Dir.glob(File.join(Dir.tmpdir, 'rpeft-adapter-*')) }
    before = downloads.call

    assert_raises(RPEFT::HubError) do
      load_adapter
    end
    assert_empty downloads.call - before
  end

  # A child forked meanwhile exits first, and must leave the directory to the process that made it.
  def test_the_directory_goes_as_the_process_that_made_it_exits
    script = <<~RUBY
      require 'rpeft'
      dir = RPEFT::Directory.temporary('rpeft-test-')
      kept = RPEFT::Directory.temporary('rpeft-test-')
      File.rename(kept, File.join(ARGV[0], 'kept'))
      Process.wait(fork {}) if Process.respond_to?(:fork)
      puts dir, File.directory?(dir)
    RUBY
    out, status = Open3.capture2(RbConfig.ruby, '-I', File.expand_path('../../lib', __dir__), '-e', script, @workdir)
    dir, after_the_child = out.lines(chomp: true)

    assert_predicate status, :success?
    assert_equal 'true', after_the_child
    refute_path_exists dir
    assert_path_exists File.join(@workdir, 'kept')
  end

  def test_what_is_saved_at_the_temporary_path_outlives_the_process
    kept = after_exit(<<~RUBY)
      FileUtils.touch(File.join(dir, 'rpeft_metadata.json'))
      away = File.join(ARGV[0], 'away')
      RPEFT::Directory.move(dir, away)
      RPEFT::Directory.move(away, dir)
    RUBY

    assert_path_exists File.join(kept, 'rpeft_metadata.json')
  ensure
    FileUtils.rm_rf(kept) if kept
  end

  def test_what_is_saved_in_place_outlives_the_process
    kept = after_exit('RPEFT::Directory.move(dir, dir)')

    assert_path_exists kept
  ensure
    FileUtils.rm_rf(kept) if kept
  end

  # The one made here still exists, so the other cannot have been given its inode number.
  def test_another_directory_in_its_place_outlives_the_process
    kept = after_exit(<<~RUBY)
      File.rename(dir, File.join(ARGV[0], 'away'))
      Dir.mkdir(dir)
    RUBY

    assert_path_exists kept
  ensure
    FileUtils.rm_rf(kept) if kept
  end

  private

  # Runs the code in a process of its own that made the temporary directory dir, and returns dir once it has exited.
  def after_exit(code)
    script = "require 'rpeft'\ndir = RPEFT::Directory.temporary('rpeft-test-')\n#{code}\nputs dir\n"
    out, status = Open3.capture2(RbConfig.ruby, '-I', File.expand_path('../../lib', __dir__), '-e', script, @workdir)

    assert_predicate status, :success?
    out.chomp
  end

  def load_adapter(**options)
    RPEFT::LoRA::Adapter.load('someone/ruby-lora', **options)
  end

  # What the repository holds: the fake backend's adapter with these values, or without metadata where that is nil.
  def serve(config: {}, metadata: {})
    files = FakeBackend::HUB_ADAPTER.dup
    files['adapter_config.json'] = JSON.generate(JSON.parse(files['adapter_config.json']).merge(config))
    metadata_file = files.delete('rpeft_metadata.json')
    files['rpeft_metadata.json'] = JSON.generate(JSON.parse(metadata_file).merge(metadata)) if metadata
    RPEFT.backend = @backend = FakeBackend.new(responses: {download_adapter: files})
  end

  def write_adapter(name, metadata)
    dir = File.join(@workdir, name)
    FileUtils.mkdir_p(dir)
    File.write(File.join(dir, 'rpeft_metadata.json'), JSON.generate(metadata))
  end

  def assert_download_removed
    dir = @backend.calls.last.last['output_dir']

    refute_path_exists dir
    refute_includes RPEFT::Directory.instance_variable_get(:@temporary), RPEFT::Directory.canonical(dir)
  end

  def in_workdir(&block)
    Dir.chdir(@workdir, &block)
  end
end
