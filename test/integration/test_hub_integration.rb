# frozen_string_literal: true

require 'test_helper'

# Runs the Python side of push_to_hub with huggingface_hub's client replaced, so nothing is uploaded and
# no token is needed. A real upload can only be checked by hand, with an account of one's own.
class TestHubIntegration < Minitest::Test
  FAKE_CLIENT = <<~PYTHON
    import huggingface_hub

    class _RpeftFakeInfo:
        def __init__(self, private):
            self.private = private

    class _RpeftFakeCommit:
        oid = "abc123"

    class _RpeftFakeApi:
        existing_private = True
        uploads = []

        def create_repo(self, repo_id, repo_type=None, private=None, exist_ok=False):
            return "https://huggingface.co/" + repo_id

        def repo_info(self, repo_id, repo_type=None):
            return _RpeftFakeInfo(_RpeftFakeApi.existing_private)

        def upload_folder(self, **kwargs):
            _RpeftFakeApi.uploads.append(kwargs)
            return _RpeftFakeCommit()

    _rpeft_real_api = huggingface_hub.HfApi
    huggingface_hub.HfApi = _RpeftFakeApi
  PYTHON

  def setup
    skip('set RPEFT_INTEGRATION=1 to run integration tests') unless ENV['RPEFT_INTEGRATION'] == '1'

    RPEFT.backend = nil
    RPEFT.check
    PyCall.exec(FAKE_CLIENT)
    @fake = PyCall.eval('_RpeftFakeApi')
    @workdir = Dir.mktmpdir('rpeft_integration')
    File.write(File.join(@workdir, 'adapter_model.safetensors'), 'weights')
    File.write(File.join(@workdir, 'adapter_config.json'), '{}')
  end

  def teardown
    PyCall.exec('huggingface_hub.HfApi = _rpeft_real_api') if @fake
    RPEFT.backend = nil
    FileUtils.remove_entry(@workdir) if @workdir
  end

  def test_uploads_the_directory_to_the_repository
    url = RPEFT::Hub.push(@workdir, 'koic/ruby-lora')
    upload = @fake.uploads.to_a.last

    assert_equal 'https://huggingface.co/koic/ruby-lora', url
    assert_equal @workdir, upload['folder_path'].to_s
    assert_equal 'koic/ruby-lora', upload['repo_id'].to_s
    assert_equal ['.*', '*/.*'], upload['ignore_patterns'].to_a.map(&:to_s)
    assert_equal PyCall.import_module('rpeft_backend._hub').REPLACED.to_a, upload['delete_patterns'].to_a
  end

  # An old unsharded model.safetensors left beside a new sharded model would be what Transformers loads, and an
  # adapter_config.json left from an adapter would make it load a merged model pushed after it as that adapter, so a push
  # deletes the weights, those configs, and RPEFT's metadata where it does not bring them, and nothing else; checked with
  # the Hub client's own filter.
  def test_the_deleted_patterns_take_the_weights_and_the_files_that_say_what_they_are
    remote = %w(model.safetensors model-00001-of-00002.safetensors model.safetensors.index.json pytorch_model.bin
                pytorch_model.bin.index.json adapter_model.safetensors sub/adapter_model.safetensors
                README.md config.json adapter_config.json rpeft_metadata.json generation_config.json tokenizer.json images/plot.png)
    patterns = PyCall.import_module('rpeft_backend._hub').REPLACED
    matched = PyCall.import_module('huggingface_hub.utils').filter_repo_objects(remote, allow_patterns: patterns)

    assert_equal %w(adapter_config.json adapter_model.safetensors config.json model-00001-of-00002.safetensors model.safetensors
                    model.safetensors.index.json pytorch_model.bin pytorch_model.bin.index.json rpeft_metadata.json sub/adapter_model.safetensors),
                 PyCall.builtins.sorted(matched).to_a.map(&:to_s)
  end

  # With the Hub client's own filter, as upload_folder applies it, since the patterns mean what it takes them to mean.
  def test_the_ignored_patterns_leave_out_hidden_entries_at_any_depth
    paths = %w(config.json model.safetensors README.md file.with.dots.txt sub/visible.txt
               .env .DS_Store .git/config .trainer/checkpoint-1/optimizer.pt sub/.env sub/.hidden/secret.txt)
    patterns = PyCall.import_module('rpeft_backend._hub').IGNORED
    filtered = PyCall.import_module('huggingface_hub.utils').filter_repo_objects(paths, ignore_patterns: patterns)

    kept = PyCall.builtins.sorted(filtered).to_a.map(&:to_s)

    assert_equal %w(README.md config.json file.with.dots.txt model.safetensors sub/visible.txt), kept
  end

  def test_refuses_a_private_upload_to_a_repository_that_is_public
    @fake.existing_private = false
    uploads = @fake.uploads.to_a.size

    error = assert_raises(RPEFT::HubError) { RPEFT::Hub.push(@workdir, 'koic/ruby-lora') }

    assert_match(/already exists and is public/, error.message)
    assert_equal uploads, @fake.uploads.to_a.size
  ensure
    @fake.existing_private = true if @fake
  end
end
