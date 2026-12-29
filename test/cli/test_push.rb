# frozen_string_literal: true

require 'test_helper'

class TestCLIPush < RPEFTTest
  def setup
    super
    @workdir = Dir.mktmpdir('rpeft_test')
    @dir = File.join(@workdir, 'ruby-lora')
    FileUtils.mkdir_p(@dir)
    File.write(File.join(@dir, 'adapter_config.json'), %({"base_model_name_or_path":"Qwen/Qwen2.5-Coder-0.5B","r":8}))
  end

  def teardown
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_pushes_an_adapter_privately_by_default
    status, out, = run_cli(['push', '--adapter', @dir, '--repo', 'koic/ruby-lora'])

    assert_equal 0, status
    assert_includes out, 'Pushed to https://huggingface.co/koic/ruby-lora (private)'
    assert_equal({'path' => @dir, 'repo_id' => 'koic/ruby-lora', 'private' => true}, @backend.calls.last.last)
  end

  def test_pushes_a_model_publicly_with_the_public_flag
    status, out, = run_cli(['push', '--model', @dir, '--repo', 'koic/ruby-model', '--public'])

    assert_equal 0, status
    assert_includes out, '(public)'
    refute @backend.calls.last.last['private']
  end

  def test_uploads_the_provenance_of_an_adapter_only_when_asked
    metadata = {'base_model' => 'Qwen/Qwen2.5-Coder-0.5B', 'training' => {'dataset' => 'train.jsonl'}}
    File.write(File.join(@dir, 'rpeft_metadata.json'), JSON.generate(metadata))
    {[] => {}, %w(--provenance) => {'dataset' => 'train.jsonl'}}.each do |options, training|
      found = nil
      @backend.stub(:push_to_hub, ->(config) { found = JSON.parse(File.read(File.join(config['path'], 'rpeft_metadata.json'))) and {'url' => 'url'} }) do
        run_cli(['push', '--adapter', @dir, '--repo', 'koic/ruby-lora', *options])
      end

      assert_equal training, found['training'], options.inspect
    end

    status, _out, err = run_cli(['push', '--model', @dir, '--repo', 'koic/ruby-lora', '--provenance'])

    assert_equal 2, status
    assert_includes err, '--provenance is of an adapter'
  end

  def test_pushes_a_local_adapter_alone
    status, _out, err = run_cli(['push', '--adapter', 'someone/ruby-lora', '--repo', 'koic/ruby-lora'])

    assert_equal 1, status
    assert_includes err, 'someone/ruby-lora is not a local directory'
    assert_empty @backend.calls
  end

  def test_requires_a_repository
    status, _out, err = run_cli(['push', '--adapter', @dir])

    assert_equal 2, status
    assert_includes err, '--repo'
  end

  def test_requires_exactly_one_of_adapter_and_model
    neither, = run_cli(['push', '--repo', 'koic/ruby-lora'])
    both, _out, err = run_cli(['push', '--adapter', @dir, '--model', @dir, '--repo', 'koic/ruby-lora'])

    assert_equal 2, neither
    assert_equal 2, both
    assert_includes err, 'exactly one of --adapter and --model'
    assert_empty @backend.calls
  end

  def test_reports_a_refused_upload_with_exit_status_one
    File.symlink(@workdir, File.join(@dir, 'link'))

    status, _out, err = run_cli(['push', '--adapter', @dir, '--repo', 'koic/ruby-lora'])

    assert_equal 1, status
    assert_includes err, 'a link'
  end
end
