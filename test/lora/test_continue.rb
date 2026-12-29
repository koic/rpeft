# frozen_string_literal: true

require 'test_helper'

# Adapter#train, which goes on from an adapter that was saved.
class TestLoRAContinue < RPEFTTest
  CONFIG = {
    'peft_type' => 'LORA', 'base_model_name_or_path' => 'fake/model', 'r' => 4, 'lora_alpha' => 8, 'lora_dropout' => 0.1,
    'target_modules' => %w(q_proj v_proj)
  }.freeze

  def setup
    super
    @workdir = File.realpath(Dir.mktmpdir('rpeft_test'))
    @source = File.join(@workdir, 'source')
    @output = File.join(@workdir, 'output')
    write_source
  end

  def teardown
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_returns_a_new_adapter_with_the_settings_of_the_old_one
    adapter = source.train(dataset: records, output_dir: @output)

    assert_equal @output, adapter.path
    assert_equal ['fake/model', 4, 8, 0.1, %w(q_proj v_proj)], [adapter.base_model, adapter.rank, adapter.alpha, adapter.dropout, adapter.target_modules]
    assert_equal({'rank' => 4, 'alpha' => 8, 'dropout' => 0.1, 'target_modules' => %w(q_proj v_proj)}, adapter.metadata['lora'])
    assert adapter.metadata.dig('training', 'continued')
    assert_includes File.read(File.join(@output, 'README.md')), "| Continued from an earlier adapter | yes |\n| Epochs | 3 |"
  end

  # So the defaults of the two are the same as well, which each states in its signature.
  def test_sends_what_training_anew_sends_but_for_the_adapter
    source.train(dataset: records, output_dir: @output)
    RPEFT::LoRA.train(model: 'fake/model', dataset: records, output_dir: File.join(@workdir, 'anew'))
    further, anew = payloads

    assert_equal [@source, {}], further.values_at('adapter_path', 'lora')
    assert_nil anew['adapter_path']
    differing = %w(adapter_path lora dataset_path output_dir provenance)

    assert_equal anew.except(*differing), further.except(*differing)
  end

  def test_passes_the_options_of_the_run_on
    options = {epochs: 1, batch_size: 2, learning_rate: 1e-4, max_length: 64, train_on_prompt: true, device: :mps, checkpoints: true, eval_split: 0.5,
               early_stopping_patience: 2, gradient_accumulation_steps: 3, gradient_checkpointing: true, seed: 7}
    seen = []
    source.train(dataset: records, output_dir: @output, **options) do |progress|
      seen << progress
    end
    sent = payloads.last

    assert_equal [1, 2, 1e-4, 64, true, 'mps', 'epoch', 0.5, 2, 3, true, 7],
                 sent.values_at('epochs', 'batch_size', 'learning_rate', 'max_length', 'train_on_prompt', 'device', 'save_strategy', 'eval_split',
                                'early_stopping_patience', 'gradient_accumulation_steps', 'gradient_checkpointing', 'seed')
    assert_equal 3, seen.size
    source.train(dataset: records, output_dir: @output, resume: true)

    assert payloads.last['resume_from_checkpoint']
  end

  def test_does_not_take_what_the_adapter_settled
    {model: 'a/b', rank: 8, alpha: 16, dropout: 0.1, target_modules: %w(k_proj), quantization: :nf4}.each do |key, value|
      assert_raises(ArgumentError, key) { source.train(dataset: records, output_dir: @output, key => value) }
    end
  end

  def test_loads_the_base_model_as_it_was_trained
    write_source(training: {'quantization' => 'nf4'})
    source.train(dataset: records, output_dir: @output)

    assert_equal 'nf4', payloads.last['quantization']

    write_source(training: {'quantization' => 'int2'})

    assert_refused(RPEFT::ModelLoadError, /unknown quantization/)
  end

  def test_a_base_model_given_to_load_is_the_one_trained_on
    adapter = RPEFT::LoRA::Adapter.load(@source, base_model: 'other/model').train(dataset: records, output_dir: @output)

    assert_equal 'other/model', payloads.last['base_model']
    assert_equal 'other/model', adapter.metadata['base_model']
  end

  def test_refuses_an_adapter_without_a_base_model
    write_source(config: {'base_model_name_or_path' => nil}, metadata: nil)

    assert_refused(RPEFT::ConfigurationError, /base model is unknown/)
  end

  def test_refuses_what_is_not_plain_lora
    write_source(config: {'peft_type' => 'LOHA'})
    assert_refused(RPEFT::ModelLoadError, /peft_type is "LOHA"/)

    write_source(config: {'megatron_config' => {'a' => 1}})
    assert_refused(RPEFT::ModelLoadError, /megatron_config/)

    File.delete(File.join(@source, 'adapter_config.json'))
    assert_refused(RPEFT::ModelLoadError, /holds no adapter_config.json/)
  end

  def test_goes_on_with_records_rendered_as_those_it_was_trained_on
    messages = [{messages: [{role: 'user', content: 'hi'}, {role: 'assistant', content: 'hello'}]}]
    write_source(training: {'dataset_format' => 'messages'})
    assert_refused(RPEFT::ConfigurationError, /trained on messages records, so it cannot go on with instruction records/)

    write_source(training: {'dataset_format' => 'text'})
    assert_refused(RPEFT::ConfigurationError, /cannot go on with messages records/, dataset: messages)
    source.train(dataset: records, output_dir: @output)

    write_source(metadata: nil)
    source.train(dataset: messages, output_dir: @output)
  end

  def test_refuses_an_output_directory_that_overlaps_the_adapter
    link = File.join(@workdir, 'link')
    File.symlink(@source, link)
    [@source, File.join(@source, 'further'), @workdir, link, File.join(link, 'further')].each do |output|
      assert_refused(RPEFT::ConfigurationError, /overlaps/, output_dir: output)
    end
  end

  def test_refuses_an_output_directory_with_a_way_into_the_adapter
    config = File.join(@source, 'adapter_config.json')
    {'adapter_config.json' => [:symlink, config], 'rpeft_metadata.json' => [:symlink, File.join(@source, 'none.json')],
     '.trainer/checkpoint-1' => [:symlink, @source], '.trainer/checkpoint-2/adapter_config.json' => [:link, config]}.each do |name, (kind, target)|
      FileUtils.rm_rf(@output)
      path = File.join(@output, name)
      FileUtils.mkdir_p([File.dirname(path), File.join(@output, '.trainer')])
      File.write(File.join(@output, 'adapter_config.json'), '{}') unless name == 'adapter_config.json'
      File.public_send(kind, target, path)

      assert_refused(RPEFT::ConfigurationError, /holds a link/, message: name)
    end
  end

  def test_refuses_an_output_directory_the_adapter_links_to
    weights = File.join(@output, 'adapter_model.safetensors')
    FileUtils.mkdir_p(@output)
    File.write(File.join(@output, 'adapter_config.json'), '{}')
    File.write(weights, 'weights')
    File.delete(File.join(@source, 'adapter_model.safetensors'))
    File.symlink(weights, File.join(@source, 'adapter_model.safetensors'))

    assert_refused(RPEFT::ConfigurationError, /overlaps .*adapter_model.safetensors/)
  end

  def test_refuses_an_adapter_with_a_link_to_a_directory
    archive = File.join(@workdir, 'archive')
    FileUtils.mkdir_p([archive, @output])
    File.symlink(@output, File.join(archive, 'checkpoint-1'))
    File.symlink(archive, File.join(@source, 'archive'))

    assert_refused(RPEFT::ConfigurationError, /holds a link that leads to no file: .*archive/)
  end

  # The output directory, once made, would give this one its metadata.
  def test_refuses_an_adapter_with_a_link_to_nothing
    write_source(metadata: nil)
    File.symlink(@output, File.join(@workdir, 'alias'))
    File.symlink(File.join(@workdir, 'alias', 'rpeft_metadata.json'), File.join(@source, 'rpeft_metadata.json'))

    assert_refused(RPEFT::ConfigurationError, /holds a link that leads to no file: .*rpeft_metadata.json/)
    refute_path_exists @output
  end

  # Also one the source reaches only through a link of its own, or not at all: it is another file's either way.
  def test_refuses_an_output_directory_with_a_file_that_has_another_name
    elsewhere = File.join(@workdir, 'elsewhere')
    FileUtils.mkdir_p([elsewhere, @output])
    File.write(File.join(elsewhere, 'adapter_config.json'), '{}')
    File.link(File.join(elsewhere, 'adapter_config.json'), File.join(@output, 'adapter_config.json'))

    assert_refused(RPEFT::ConfigurationError, /holds a link/)
  end

  def test_the_adapter_stays_as_it_is
    before = contents(@source)
    source.train(dataset: records, output_dir: @output)
    [RPEFT::TrainingError.new('failed'), Interrupt.new].each do |error|
      assert_raises(error.class) { source.train(dataset: records, output_dir: @output) { raise error } }
    end

    assert_equal before, contents(@source)
  end

  def test_a_failed_run_leaves_no_temporary_directory
    RPEFT.backend = @backend = FakeBackend.new(error: RPEFT::TrainingError.new('failed'))
    adapters = -> { Dir.glob(File.join(Dir.tmpdir, 'rpeft-adapter-*')) }
    before = adapters.call

    assert_raises(RPEFT::TrainingError) do
      source.train(dataset: records, device: :cpu)
    end
    assert_empty adapters.call - before
  end

  private

  def source
    RPEFT::LoRA::Adapter.load(@source)
  end

  def records
    [{instruction: 'Say hi', output: 'hi'}, {instruction: 'Say yes', output: 'yes'}]
  end

  def write_source(config: {}, metadata: {}, training: {})
    FileUtils.rm_rf(@source)
    FileUtils.mkdir_p(@source)
    File.write(File.join(@source, 'adapter_config.json'), JSON.generate(CONFIG.merge(config)))
    File.write(File.join(@source, 'adapter_model.safetensors'), 'weights')
    return unless metadata

    File.write(File.join(@source, 'rpeft_metadata.json'), JSON.generate({'base_model' => 'fake/model', 'training' => training}.merge(metadata)))
  end

  def assert_refused(error_class, pattern, dataset: records, output_dir: @output, message: nil)
    trained = payloads.size
    error = assert_raises(error_class, message) { source.train(dataset: dataset, output_dir: output_dir) }

    assert_match(pattern, error.message, message)
    assert_equal trained, payloads.size, message
  end

  def payloads
    @backend.calls.filter_map { |name, config| config if name == :train_lora }
  end

  def contents(dir)
    Dir.children(dir).sort.to_h { |name| [name, File.read(File.join(dir, name))] }
  end
end
