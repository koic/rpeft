# frozen_string_literal: true

require 'test_helper'

# Loads an adapter by its Hub id with the real Hub client, offline, from a cache laid out here as the client lays it out,
# so it needs neither a token nor a repository; see test_lora_integration.rb for what the environment needs.
class TestHubAdapterIntegration < Minitest::Test
  TINY_MODEL = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
  REPO = 'someone/ruby-lora'
  FIRST = 'a' * 40
  SECOND = 'b' * 40

  def setup
    skip('set RPEFT_INTEGRATION=1 to run integration tests') unless ENV['RPEFT_INTEGRATION'] == '1'

    RPEFT.backend = nil
    RPEFT.check
    @workdir = File.realpath(Dir.mktmpdir('rpeft_integration'))
    @adapter = train
    @cache = File.join(@workdir, 'cache')
    FileUtils.mkdir_p(@cache)
    PyCall.exec(<<~PYTHON)
      import huggingface_hub
      rpeft_hub_cache = huggingface_hub.constants.HF_HUB_CACHE
      rpeft_hub_offline = huggingface_hub.constants.HF_HUB_OFFLINE
      rpeft_hub_download = huggingface_hub.hf_hub_download
    PYTHON
    # The base model stays in the user's own cache.
    base = "models--#{TINY_MODEL.sub('/', '--')}"
    File.symlink(File.join(PyCall.eval('rpeft_hub_cache').to_s, base), File.join(@cache, base))
    PyCall.eval('setattr').call(PyCall.eval('huggingface_hub.constants'), 'HF_HUB_CACHE', @cache)
    PyCall.exec('huggingface_hub.constants.HF_HUB_OFFLINE = True')
  end

  def teardown
    if @cache
      PyCall.exec(<<~PYTHON)
        huggingface_hub.constants.HF_HUB_CACHE = rpeft_hub_cache
        huggingface_hub.constants.HF_HUB_OFFLINE = rpeft_hub_offline
        huggingface_hub.hf_hub_download = rpeft_hub_download
      PYTHON
    end
    RPEFT.backend = nil
    FileUtils.remove_entry(@workdir) if @workdir
  end

  def test_everything_an_adapter_does_works_by_id
    cache(FIRST, adapter_files)
    adapter = RPEFT::LoRA::Adapter.load(REPO)
    answer = @adapter.chat([{role: 'user', content: 'Say hi'}], max_new_tokens: 4, device: :cpu)

    assert_equal answer, adapter.chat([{role: 'user', content: 'Say hi'}], max_new_tokens: 4, device: :cpu)
    adapter.open(device: :cpu) do |loaded|
      assert_equal answer, loaded.chat([{role: 'user', content: 'Say hi'}], max_new_tokens: 4)
    end
    assert_equal 1, adapter.evaluate([{instruction: 'Say hi', output: 'hi'}], max_new_tokens: 2, device: :cpu).examples.size
    assert_path_exists File.join(adapter.merge(output_dir: File.join(@workdir, 'merged')).path, 'config.json')
  end

  # The snapshot is shared, so another tool may have fetched what RPEFT leaves out, as links or, where the file system has
  # none, as files.
  def test_only_the_three_files_are_taken_and_as_copies
    [true, false].each_with_index do |links, index|
      repo = "someone/adapter-#{index}"
      cache(FIRST, adapter_files.merge('adapter_model.bin' => 'pickle', 'tokenizer.json' => '{}', 'run.py' => 'code'), repo: repo, links: links)

      dir = RPEFT::LoRA::Adapter.load(repo).path

      assert_equal %w(adapter_config.json adapter_model.safetensors rpeft_metadata.json), Dir.children(dir).sort
      assert(Dir.children(dir).none? { |name| File.symlink?(File.join(dir, name)) })
    end
  end

  def test_the_revision_picks_the_commit_of_every_file
    other = JSON.generate(JSON.parse(adapter_files['rpeft_metadata.json']).merge('created_at' => 'the second'))
    cache(FIRST, adapter_files)
    cache(SECOND, adapter_files.merge('rpeft_metadata.json' => other))

    assert_equal 'the second', RPEFT::LoRA::Adapter.load(REPO).metadata['created_at']
    refute_equal 'the second', RPEFT::LoRA::Adapter.load(REPO, revision: FIRST).metadata['created_at']
  end

  def test_what_is_not_cached_is_told_from_what_is_absent
    %w(adapter_config.json adapter_model.safetensors rpeft_metadata.json).each_with_index do |name, index|
      repo = "someone/partial-#{index}"
      cache(FIRST, adapter_files.except(name), repo: repo)

      error = assert_raises(RPEFT::HubError) { RPEFT::LoRA::Adapter.load(repo) }
      assert_match(/#{Regexp.escape(name)} of #{repo} is not in the Hugging Face cache/, error.message)
    end

    cache(FIRST, adapter_files.except('rpeft_metadata.json'), repo: 'someone/peft', absent: ['rpeft_metadata.json'])
    assert_empty RPEFT::LoRA::Adapter.load('someone/peft').metadata

    cache(FIRST, adapter_files.except('adapter_model.safetensors').merge('adapter_model.bin' => 'pickle'),
          repo: 'someone/pickle', absent: ['adapter_model.safetensors'])
    error = assert_raises(RPEFT::ModelLoadError) { RPEFT::LoRA::Adapter.load('someone/pickle') }
    assert_match(/as safetensors alone/, error.message)
  end

  # What the client raises when the Hub answers, with its own classes.
  def test_the_answers_of_the_hub
    PyCall.exec(<<~PYTHON)
      import sys
      from huggingface_hub import errors
      # httpx, or httpx2 from huggingface_hub 2.
      rpeft_hub_http = sys.modules[errors.Response.__module__.partition(".")[0]]
      rpeft_hub_error = None
      def rpeft_hub_answer(*args, **kwargs):
          response = rpeft_hub_http.Response(404, request=rpeft_hub_http.Request("GET", "https://huggingface.co"))
          raise getattr(errors, rpeft_hub_error)("the client's text", response=response)
      huggingface_hub.hf_hub_download = rpeft_hub_answer
    PYTHON
    {'RepositoryNotFoundError' => [RPEFT::HubError, /neither a directory here nor a repository/],
     'GatedRepoError' => [RPEFT::HubError, /accept terms/],
     'RevisionNotFoundError' => [RPEFT::HubError, /has no revision v9/],
     'RemoteEntryNotFoundError' => [RPEFT::ModelLoadError, /holds no adapter_config.json/]}.each do |name, (error_class, message)|
      PyCall.exec("rpeft_hub_error = '#{name}'")

      assert_match(message, assert_raises(error_class, name) { RPEFT::LoRA::Adapter.load(REPO, revision: 'v9') }.message)
    end
  end

  private

  def train
    RPEFT::LoRA.train(
      model: TINY_MODEL, dataset: [{instruction: 'Say hi', output: 'hi'}] * 2, output_dir: File.join(@workdir, 'adapter'), rank: 2,
      epochs: 1, batch_size: 2, max_length: 64, device: :cpu
    )
  end

  def adapter_files
    %w(adapter_config.json adapter_model.safetensors rpeft_metadata.json).to_h { |name| [name, File.binread(File.join(@adapter.path, name))] }
  end

  # A repository in the client's cache: main at this commit, its files as links into blobs or as files, and the names the
  # Hub said it does not hold.
  def cache(commit, files, repo: REPO, links: true, absent: [])
    root = File.join(@cache, "models--#{repo.sub('/', '--')}")
    snapshot = File.join(root, 'snapshots', commit)
    FileUtils.mkdir_p([snapshot, File.join(root, 'refs'), File.join(root, 'blobs'), File.join(root, '.no_exist', commit)])
    File.write(File.join(root, 'refs', 'main'), commit)
    files.each do |name, content|
      if links
        File.binwrite(File.join(root, 'blobs', "#{commit}-#{name}"), content)
        File.symlink("../../blobs/#{commit}-#{name}", File.join(snapshot, name))
      else
        File.binwrite(File.join(snapshot, name), content)
      end
    end
    absent.each { |name| File.write(File.join(root, '.no_exist', commit, name), '') }
  end
end
