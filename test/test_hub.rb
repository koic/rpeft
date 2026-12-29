# frozen_string_literal: true

require 'test_helper'

class TestHub < RPEFTTest
  def setup
    super
    @workdir = Dir.mktmpdir('rpeft_test')
    @dir = File.join(@workdir, 'ruby-lora')
    FileUtils.mkdir_p(@dir)
    File.write(File.join(@dir, 'adapter_model.safetensors'), 'weights')
    write_json('adapter_config.json', 'base_model_name_or_path' => 'Qwen/Qwen2.5-Coder-0.5B')
    write_json('rpeft_metadata.json', 'kind' => 'lora_adapter', 'base_model' => 'Qwen/Qwen2.5-Coder-0.5B')
  end

  def teardown
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_pushes_privately_by_default_and_returns_the_url
    url = RPEFT::Hub.push(@dir, 'koic/ruby-lora')

    assert_equal 'https://huggingface.co/koic/ruby-lora', url
    assert_equal [[:push_to_hub, {'path' => @dir, 'repo_id' => 'koic/ruby-lora', 'private' => true}]], @backend.calls
  end

  def test_pushes_publicly_only_when_asked
    RPEFT::Hub.push(@dir, 'koic/ruby-lora', private: false)

    refute @backend.calls.last.last['private']
  end

  def test_rejects_a_private_option_that_is_not_true_or_false
    assert_raises(RPEFT::ConfigurationError) do
      RPEFT::Hub.push(@dir, 'koic/ruby-lora', private: nil)
    end
    assert_empty @backend.calls
  end

  def test_rejects_a_repository_id_without_an_owner
    error = assert_raises(RPEFT::ConfigurationError) { RPEFT::Hub.push(@dir, 'ruby-lora') }

    assert_match(%r|user/name|, error.message)
    assert_empty @backend.calls
  end

  def test_rejects_a_repository_id_that_is_a_url_or_a_path
    ['https://huggingface.co/koic/ruby-lora', '../koic/ruby-lora', 'koic/ruby-lora/extra', nil].each do |repo_id|
      assert_raises(RPEFT::ConfigurationError) { RPEFT::Hub.push(@dir, repo_id) }
    end
    assert_empty @backend.calls
  end

  def test_rejects_a_hub_model_id_as_there_is_nothing_local_to_push
    error = assert_raises(RPEFT::ConfigurationError) { RPEFT::Hub.push('Qwen/Qwen2.5-Coder-0.5B', 'koic/copy') }

    assert_match(/not a local directory/, error.message)
  end

  def test_refuses_a_link_whose_target_would_be_published
    secret = File.join(@workdir, 'secret.txt')
    File.write(secret, 'token')
    File.symlink(secret, File.join(@dir, 'notes.txt'))

    error = assert_raises(RPEFT::ConfigurationError) { RPEFT::Hub.push(@dir, 'koic/ruby-lora') }

    assert_match(/notes\.txt, a link/, error.message)
    assert_empty @backend.calls
  end

  def test_leaves_the_name_of_the_dataset_out
    metadata = {'base_model' => 'Qwen/Qwen2.5-Coder-0.5B', 'training' => {'dataset' => 'acme-customers.jsonl', 'epochs' => 3}}
    write_json('rpeft_metadata.json', metadata)
    FileUtils.mkdir_p(File.join(@dir, 'more'))
    write_json('more/rpeft_metadata.json', metadata)
    File.write(File.join(@dir, '.env'), 'secret')
    uploaded = nil
    push = lambda { |config|
      path = config['path']
      files = Dir.glob('**/*', File::FNM_DOTMATCH, base: path).select { |name| File.file?(File.join(path, name)) }
      uploaded = [path, files.to_h { |name| [name, File.read(File.join(path, name))] }]
      {'url' => 'https://huggingface.co/koic/ruby-lora'}
    }
    @backend.stub(:push_to_hub, push) do
      assert_equal 'https://huggingface.co/koic/ruby-lora', RPEFT::Hub.push(@dir, 'koic/ruby-lora')
    end
    path, files = uploaded

    assert_equal %w(adapter_config.json adapter_model.safetensors more/rpeft_metadata.json rpeft_metadata.json), files.keys.sort
    assert_equal 'weights', files['adapter_model.safetensors']
    %w(rpeft_metadata.json more/rpeft_metadata.json).each do |name|
      assert_equal({'base_model' => 'Qwen/Qwen2.5-Coder-0.5B', 'training' => {'epochs' => 3}}, JSON.parse(files[name]))
      assert_equal metadata, JSON.parse(File.read(File.join(@dir, name))), 'the adapter here keeps it'
    end
    refute_path_exists path
  end

  # A disk that tells names apart by case is needed for two such names, so the copy is made to lose one.
  def test_uploads_what_tells_of_the_data_only_when_asked
    training = {
      'dataset' => 'train.jsonl', 'dataset_sha256' => 'a' * 64, 'eval_dataset' => 'test.jsonl', 'eval_dataset_sha256' => 'b' * 64,
      'earlier_runs' => [{'dataset' => 'old.jsonl'}], 'epochs' => 3
    }
    metadata = {'base_model' => 'Qwen/Qwen2.5-Coder-0.5B', 'base_model_revision' => 'c' * 40, 'training' => training, 'evaluations' => [{'dataset' => 'test.jsonl', 'passed' => 1}]}
    write_json('rpeft_metadata.json', metadata)
    uploaded = lambda { |**options|
      found = nil
      @backend.stub(:push_to_hub, ->(config) { found = JSON.parse(File.read(File.join(config['path'], 'rpeft_metadata.json'))) and {'url' => 'url'} }) do
        RPEFT::Hub.push(@dir, 'koic/ruby-lora', **options)
      end
      found
    }

    assert_equal metadata.except('evaluations').merge('training' => {'earlier_runs' => nil, 'epochs' => 3}), uploaded.call
    assert_equal metadata, uploaded.call(provenance: true)
    assert_raises(RPEFT::ConfigurationError) do
      uploaded.call(provenance: nil)
    end

    write_json('rpeft_metadata.json', metadata.merge('training' => {'epochs' => 3}))

    refute_includes uploaded.call, 'evaluations'
  end

  def test_uploads_no_copy_that_lacks_a_file
    write_json('rpeft_metadata.json', 'training' => {'dataset' => 'train.jsonl'})
    FileUtils.stub(:copy_file, nil) do
      assert_match(/takes for the same/, assert_raises(RPEFT::ConfigurationError) { RPEFT::Hub.push(@dir, 'koic/ruby-lora') }.message)
    end
    assert_empty @backend.calls
  end

  def test_refuses_the_examples_of_a_dataset
    %w(answers.jsonl more/TRAIN.JSONL).each do |name|
      path = File.join(@dir, name)
      FileUtils.mkdir_p(File.dirname(path))
      File.write(path, '{}')
      error = assert_raises(RPEFT::ConfigurationError, name) { RPEFT::Hub.push(@dir, 'koic/ruby-lora') }

      assert_match(/#{Regexp.escape(name)}, whose examples the upload would publish/, error.message)
      File.delete(path)
    end
    assert_empty @backend.calls
  end

  def test_refuses_a_special_file
    File.mkfifo(File.join(@dir, 'pipe'))

    assert_raises(RPEFT::ConfigurationError) do
      RPEFT::Hub.push(@dir, 'koic/ruby-lora')
    end
    assert_empty @backend.calls
  end

  def test_refuses_a_hard_link_that_may_share_another_files_contents
    secret = File.join(@workdir, 'secret.txt')
    File.write(secret, 'token')
    File.link(secret, File.join(@dir, 'notes.txt'))

    error = assert_raises(RPEFT::ConfigurationError) { RPEFT::Hub.push(@dir, 'koic/ruby-lora') }

    assert_match(/notes\.txt, a hard link/, error.message)
    assert_empty @backend.calls
  end

  def test_checks_a_directory_reached_through_a_link
    File.symlink(@workdir, File.join(@dir, 'inner-link'))
    link = File.join(@workdir, 'link-to-adapter')
    File.symlink(@dir, link)

    error = assert_raises(RPEFT::ConfigurationError) { RPEFT::Hub.push(link, 'koic/ruby-lora') }

    assert_match(/inner-link, a link/, error.message)
    assert_empty @backend.calls
  end

  def test_pushes_a_directory_whose_record_is_not_a_json_object
    File.write(File.join(@dir, 'rpeft_metadata.json'), '[]')

    assert_equal 'https://huggingface.co/koic/ruby-lora', RPEFT::Hub.push(@dir, 'koic/ruby-lora')
  end

  def test_ignores_what_the_checkpoints_hold_as_they_are_not_uploaded
    checkpoints = File.join(@dir, '.trainer', 'checkpoint-1')
    FileUtils.mkdir_p(checkpoints)
    File.symlink(@workdir, File.join(checkpoints, 'link'))

    assert_equal 'https://huggingface.co/koic/ruby-lora', RPEFT::Hub.push(@dir, 'koic/ruby-lora')
  end

  def test_refuses_a_local_base_model_path_recorded_in_the_metadata
    write_json('rpeft_metadata.json', 'kind' => 'lora_adapter', 'base_model' => '/Users/someone/models/base')

    error = assert_raises(RPEFT::ConfigurationError) { RPEFT::Hub.push(@dir, 'koic/ruby-lora') }

    assert_match(/rpeft_metadata\.json records the local base model path/, error.message)
    assert_empty @backend.calls
  end

  def test_refuses_a_local_base_model_path_recorded_by_peft
    write_json('adapter_config.json', 'base_model_name_or_path' => '/Users/someone/models/base')

    error = assert_raises(RPEFT::ConfigurationError) { RPEFT::Hub.push(@dir, 'koic/ruby-lora') }

    assert_match(/adapter_config\.json records/, error.message)
  end

  def test_refuses_a_local_base_model_path_recorded_by_an_adapter_in_a_directory_of_its_own
    # PEFT saves an adapter other than the default one in a directory named after it.
    FileUtils.mkdir_p(File.join(@dir, 'other'))
    write_json(File.join('other', 'adapter_config.json'), 'base_model_name_or_path' => '/Users/someone/models/base')

    error = assert_raises(RPEFT::ConfigurationError) { RPEFT::Hub.push(@dir, 'koic/ruby-lora') }

    assert_match(%r|\Aother/adapter_config\.json records the local base model path|, error.message)
    assert_empty @backend.calls
  end

  def test_refuses_a_local_base_model_path_in_a_directory_reached_through_a_link
    write_json('rpeft_metadata.json', 'kind' => 'lora_adapter', 'base_model' => '/Users/someone/models/base')
    link = File.join(@workdir, 'latest')
    File.symlink(@dir, link)

    error = assert_raises(RPEFT::ConfigurationError) { RPEFT::Hub.push(link, 'koic/ruby-lora') }

    assert_match(/\Arpeft_metadata\.json records the local base model path/, error.message)
    assert_empty @backend.calls
  end

  def test_ignores_a_local_base_model_path_in_a_hidden_directory_as_it_is_not_uploaded
    FileUtils.mkdir_p(File.join(@dir, '.trainer', 'checkpoint-1'))
    write_json(File.join('.trainer', 'checkpoint-1', 'adapter_config.json'), 'base_model_name_or_path' => '/Users/someone/models/base')

    assert_equal 'https://huggingface.co/koic/ruby-lora', RPEFT::Hub.push(@dir, 'koic/ruby-lora')
  end

  def test_refuses_a_name_with_control_characters_which_the_upload_would_print
    File.write(File.join(@dir, "notes\e[2J.txt"), 'notes')

    error = assert_raises(RPEFT::ConfigurationError) { RPEFT::Hub.push(@dir, 'koic/ruby-lora') }

    assert_includes error.message, '"notes\e[2J.txt", a name with control characters'
    refute_includes error.message, "\e"
    assert_empty @backend.calls
  end

  def test_pushes_a_model_directory_that_records_no_base_model
    FileUtils.rm(File.join(@dir, 'rpeft_metadata.json'))
    FileUtils.rm(File.join(@dir, 'adapter_config.json'))
    write_json('config.json', 'model_type' => 'qwen2')

    assert_equal 'https://huggingface.co/koic/model', RPEFT::Hub.push(@dir, 'koic/model')
  end

  def test_refuses_a_directory_that_is_neither_a_model_nor_an_adapter
    project = File.join(@workdir, 'project')
    FileUtils.mkdir_p(project)
    File.write(File.join(project, 'secrets.yml'), 'password: hunter2')

    error = assert_raises(RPEFT::ConfigurationError) { RPEFT::Hub.push(project, 'koic/oops') }

    assert_match(/neither a model nor an adapter directory/, error.message)
    assert_empty @backend.calls
  end

  def test_model_refuses_to_push_a_directory_that_is_not_a_model
    project = File.join(@workdir, 'project')
    FileUtils.mkdir_p(project)

    assert_raises(RPEFT::ConfigurationError) do
      RPEFT::Model.new(path: project).push_to_hub('koic/oops')
    end
    assert_empty @backend.calls
  end

  def test_ignores_hidden_entries_at_any_depth_as_they_are_not_uploaded
    File.symlink(@workdir, File.join(@dir, '.link'))
    FileUtils.mkdir_p(File.join(@dir, 'sub', '.cache'))
    File.symlink(@workdir, File.join(@dir, 'sub', '.cache', 'link'))

    assert_equal 'https://huggingface.co/koic/ruby-lora', RPEFT::Hub.push(@dir, 'koic/ruby-lora')
  end

  def test_adapter_pushes_its_own_directory
    adapter = RPEFT::LoRA::Adapter.load(@dir)

    assert_equal 'https://huggingface.co/koic/ruby-lora', adapter.push_to_hub('koic/ruby-lora')
    assert_equal @dir, @backend.calls.last.last['path']
  end

  def test_model_pushes_its_own_directory_publicly_when_asked
    model = RPEFT::Model.new(path: @dir)

    model.push_to_hub('koic/ruby-model', private: false)

    assert_equal({'path' => @dir, 'repo_id' => 'koic/ruby-model', 'private' => false}, @backend.calls.last.last)
  end

  def test_backend_failures_surface_as_hub_errors
    RPEFT.backend = FakeBackend.new(error: RPEFT::HubError.new('not logged in to the Hugging Face Hub'))

    error = assert_raises(RPEFT::HubError) { RPEFT::Hub.push(@dir, 'koic/ruby-lora') }

    assert_match(/not logged in/, error.message)
  end

  private

  def write_json(name, content)
    File.write(File.join(@dir, name), JSON.generate(content))
  end
end
