# frozen_string_literal: true

require 'test_helper'

class TestLoRATrain < RPEFTTest
  def setup
    super
    @workdir = Dir.mktmpdir('rpeft_test')
    @dataset = File.join(@workdir, 'train.jsonl')
    File.write(@dataset, %({"text":"User: hi\\nAssistant: hello"}\n))
  end

  def teardown
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_returns_an_adapter_with_the_lora_configuration
    adapter = train(rank: 4, alpha: 8)

    assert_instance_of RPEFT::LoRA::Adapter, adapter
    assert_equal 'fake/model', adapter.base_model
    assert_equal 4, adapter.rank
    assert_equal 8, adapter.alpha
    assert_in_delta 0.05, adapter.dropout
    assert_equal File.join(@workdir, 'adapter'), adapter.path
  end

  def test_leaves_the_layers_to_peft_when_told
    train(target_modules: nil)

    assert_nil @backend.calls.last.last['lora'].fetch('target_modules')
  end

  def test_sends_the_training_configuration_to_the_backend
    train

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    assert_equal 'fake/model', config['base_model']
    assert_equal @dataset, config['dataset_path']
    assert_equal 8, config.dig('lora', 'r')
    assert_equal 16, config.dig('lora', 'alpha')
    assert_in_delta 0.05, config.dig('lora', 'dropout')
    assert_equal 'all-linear', config.dig('lora', 'target_modules')
    assert_equal 3, config['epochs']
    assert_equal 4, config['batch_size']
    assert_in_delta 2e-4, config['learning_rate']
    assert_equal 512, config['max_length']
    assert_equal 'cpu', config['device']
  end

  def test_resolves_auto_device_before_calling_the_backend
    train

    assert_equal :detect_device, @backend.calls.first.first
    _name, config = @backend.calls.find { |call| call.first == :train_lora }
    assert_equal 'cpu', config['device']
  end

  def test_passes_an_explicit_device_through_without_detection
    train(device: :mps)

    refute(@backend.calls.any? { |call| call.first == :detect_device })
    _name, config = @backend.calls.find { |call| call.first == :train_lora }
    assert_equal 'mps', config['device']
  end

  def test_records_the_resolved_target_modules_from_the_backend
    adapter = train

    assert_equal %w(down_proj gate_proj k_proj o_proj q_proj up_proj v_proj), adapter.target_modules
  end

  def test_writes_rpeft_metadata_into_the_adapter_directory
    adapter = train(epochs: 2)

    metadata = JSON.parse(File.read(File.join(adapter.path, 'rpeft_metadata.json')))

    assert_equal 1, metadata['schema_version']
    assert_equal 'lora_adapter', metadata['kind']
    assert_equal 'fake/model', metadata['base_model']
    assert_equal 8, metadata.dig('lora', 'rank')
    assert_equal %w(down_proj gate_proj k_proj o_proj q_proj up_proj v_proj), metadata.dig('lora', 'target_modules')
    assert_equal 2, metadata.dig('training', 'epochs')
    assert_in_delta 2.5, metadata.dig('training', 'train_loss')
    assert_equal 'cpu', metadata.dig('training', 'device')
  end

  def test_writes_a_model_card_that_says_how_the_adapter_was_trained
    adapter = train(epochs: 2, batch_size: 1, gradient_accumulation_steps: 4)
    card = File.read(File.join(adapter.path, 'README.md'))
    front_matter = card[/\A---\n(.*?)\n---\n/m, 1].lines(chomp: true).to_h { |line| line.split(': ', 2) }

    assert_equal(
      {'base_model' => '"fake/model"', 'base_model_relation' => '"adapter"', 'library_name' => '"peft"',
       'pipeline_tag' => '"text-generation"', 'tags' => '["lora","rpeft"]'},
      front_matter
    )
    assert_includes card, "A LoRA adapter for [fake/model](https://huggingface.co/fake/model), trained with [RPEFT](https://github.com/koic/rpeft) #{RPEFT::VERSION}."
    assert_includes card, "| Method | LoRA |\n| Rank | 8 |\n| Alpha | 16 |\n| Dropout | 0.05 |\n| Target modules | `down_proj`, `gate_proj`, `k_proj`, `o_proj`, `q_proj`, `up_proj`, `v_proj` |\n| Epochs | 2 |"
    assert_includes card, "| Batch size | 1 |\n| Gradient accumulation steps | 4 |\n"
    assert_includes card, "| Dataset format | text |\n| Trained on the prompt | no |"
    assert_includes card, "# LoRA adapter for fake/model\n"
    assert_includes card, "adapter = RPEFT::LoRA::Adapter.load('.')\nadapter.generate('Hello')"
    assert_includes card, %(model = AutoPeftModelForCausalLM.from_pretrained(".")\n```)
    # What the card leaves to the metadata: the data, the machine, and the losses.
    %w(train.jsonl cpu 2.5).each { |value| refute_includes card, value }
  end

  def test_names_4_bit_training_and_chat_in_the_model_card
    File.write(@dataset, %({"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]}\n))

    card = File.read(File.join(train(quantization: :nf4).path, 'README.md'))

    assert_includes card, '| Method | QLoRA, the base model loaded in nf4 |'
    assert_includes card, "adapter.chat([{role: 'user', content: 'Hello'}])"
    # PEFT reads no rpeft_metadata.json, so the example loads the base model in 4-bit itself.
    assert_includes card, <<~PYTHON
      quantization_config = BitsAndBytesConfig(
          load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True
      )
      model = AutoPeftModelForCausalLM.from_pretrained(".", quantization_config=quantization_config)
    PYTHON
  end

  def test_keeps_the_directory_name_out_of_the_model_card
    # Neither where the adapter ends up nor safe to put into the card's code.
    adapter = train(output_dir: File.join(@workdir, %(alice's "adapter")))

    refute_includes File.read(File.join(adapter.path, 'README.md')), 'alice'
  end

  def test_leaves_a_local_base_model_out_of_the_model_card
    base = File.join(@workdir, 'base-model')
    FileUtils.mkdir_p(base)

    card = File.read(File.join(train(model: base).path, 'README.md'))

    refute_match(/^base_model/, card)
    assert_includes card, 'A LoRA adapter for its base model, trained with'
    refute_includes card, @workdir
  end

  def test_records_the_dataset_file_name_rather_than_its_path
    adapter = train(provenance: true)

    assert_equal 'train.jsonl', adapter.metadata.dig('training', 'dataset')
  end

  def test_records_the_original_file_name_of_an_instruction_dataset
    File.write(@dataset, %({"instruction":"Say hi","output":"hi"}\n))

    adapter = train(provenance: true)

    assert_equal 'train.jsonl', adapter.metadata.dig('training', 'dataset')
  end

  def test_records_no_dataset_name_for_in_memory_records
    adapter = RPEFT::LoRA.train(
      model: 'fake/model',
      dataset: [{text: 'from memory'}],
      output_dir: File.join(@workdir, 'adapter')
    )

    assert_nil adapter.metadata.dig('training', 'dataset')
  end

  def test_creates_a_temporary_output_directory_by_default
    adapter = RPEFT::LoRA.train(model: 'fake/model', dataset: @dataset)

    assert File.directory?(adapter.path)
    assert_path_exists File.join(adapter.path, 'rpeft_metadata.json')
  ensure
    FileUtils.remove_entry(adapter.path) if adapter
  end

  def test_rejects_a_non_positive_rank
    error = assert_raises(RPEFT::ConfigurationError) { train(rank: 0) }

    assert_match(/rank/, error.message)
  end

  def test_rejects_a_non_integer_rank
    assert_raises(RPEFT::ConfigurationError) { train(rank: '8') }
  end

  def test_rejects_an_out_of_range_dropout
    assert_raises(RPEFT::ConfigurationError) { train(dropout: 1.5) }
  end

  def test_sends_the_seed_to_the_backend_and_records_it
    [[{}, 42], [{seed: 0}, 0], [{seed: (2**32) - 1}, (2**32) - 1]].each do |options, expected|
      adapter = train(**options, output_dir: File.join(@workdir, "seed-#{expected}"))

      assert_equal expected, @backend.calls.last.last['seed']
      assert_equal expected, adapter.metadata.dig('training', 'seed')
      assert_includes File.read(File.join(adapter.path, 'README.md')), "| Seed | #{expected} |"
    end
  end

  def test_rejects_a_seed_numpy_would_not_take
    [-1, 2**32, 1.0, '1', nil, true].each do |seed|
      error = assert_raises(RPEFT::ConfigurationError) { train(seed: seed) }

      assert_match(/seed must be an Integer from 0 to 2\*\*32 - 1/, error.message)
    end
    assert_empty(@backend.calls.select { |call| call.first == :train_lora })
  end

  def test_rejects_a_non_array_target_modules
    assert_raises(RPEFT::ConfigurationError) { train(target_modules: 'q_proj') }
  end

  def test_all_linear_reaches_the_backend_as_the_string_peft_takes
    %w(all-linear All-Linear).each_with_index do |target_modules, index|
      train(target_modules: target_modules, output_dir: File.join(@workdir, "all-linear-#{index}"))

      assert_equal 'all-linear', @backend.calls.last.last.dig('lora', 'target_modules')
    end
  end

  def test_refuses_all_linear_in_an_array_where_peft_would_take_it_for_the_name_of_a_layer
    [%w(all-linear), %w(q_proj All-Linear)].each do |target_modules|
      error = assert_raises(RPEFT::ConfigurationError) { train(target_modules: target_modules) }
      assert_match(/takes 'all-linear' alone, as a String/, error.message)
    end
    assert_empty @backend.calls
  end

  def test_rejects_a_non_positive_epochs
    assert_raises(RPEFT::ConfigurationError) { train(epochs: 0) }
  end

  def test_records_a_local_base_model_as_an_absolute_path
    FileUtils.mkdir_p(File.join(@workdir, 'models', 'base'))

    adapter = Dir.chdir(@workdir) { train(model: 'models/base') }

    _name, config = @backend.calls.find { |call| call.first == :train_lora }
    expected = File.join(File.realpath(@workdir), 'models', 'base')
    assert_equal expected, File.realpath(config['base_model'])
    assert_equal config['base_model'], adapter.base_model
    assert_equal config['base_model'], adapter.metadata['base_model']
  end

  def test_keeps_a_hub_model_id_verbatim
    train(model: 'Qwen/Qwen2.5-Coder-0.5B')

    _name, config = @backend.calls.find { |call| call.first == :train_lora }
    assert_equal 'Qwen/Qwen2.5-Coder-0.5B', config['base_model']
  end

  def test_rejects_wrong_argument_types_before_calling_the_backend
    assert_raises(RPEFT::ConfigurationError) do
      RPEFT::LoRA.train(model: nil, dataset: @dataset)
    end
    assert_raises(RPEFT::ConfigurationError) do
      RPEFT::LoRA.train(model: 'fake/model', dataset: 42)
    end
    assert_raises(RPEFT::ConfigurationError) do
      train(output_dir: 42)
    end
    assert_raises(RPEFT::ConfigurationError) do
      train(device: nil)
    end
    assert_empty @backend.calls
  end

  def test_rejects_an_unknown_device
    error = assert_raises(RPEFT::ConfigurationError) { train(device: :tpu) }

    assert_match(/device/, error.message)
  end

  def test_raises_when_the_dataset_file_is_missing
    error = assert_raises(RPEFT::DatasetError) {
      RPEFT::LoRA.train(model: 'fake/model', dataset: File.join(@workdir, 'none.jsonl'))
    }

    assert_match(/not found/, error.message)
    assert_empty @backend.calls
  end

  def test_raises_when_the_dataset_is_empty
    File.write(@dataset, "\n")

    assert_raises(RPEFT::DatasetError) { train }
  end

  def test_raises_when_the_dataset_is_not_jsonl
    File.write(@dataset, "plain text\n")

    assert_raises(RPEFT::DatasetError) { train }
  end

  def test_disables_checkpoints_by_default
    train

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    assert_equal 'no', config['save_strategy']
    refute config['resume_from_checkpoint']
  end

  def test_saves_a_checkpoint_per_epoch_when_asked
    train(checkpoints: true)

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    assert_equal 'epoch', config['save_strategy']
  end

  def test_requests_a_resume_when_asked
    train(checkpoints: true, resume: true)

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    assert config['resume_from_checkpoint']
  end

  def test_refuses_an_output_dir_holding_unrelated_files
    output = File.join(@workdir, 'project')
    FileUtils.mkdir_p(output)
    File.write(File.join(output, 'README.md'), "# Project\n")

    error = assert_raises(RPEFT::ConfigurationError) { train(output_dir: output) }

    assert_match(/not empty/, error.message)
    assert_equal "# Project\n", File.read(File.join(output, 'README.md'))
    assert_empty @backend.calls
  end

  def test_trains_into_an_existing_empty_output_dir
    output = File.join(@workdir, 'empty')
    FileUtils.mkdir_p(output)

    assert_equal output, train(output_dir: output).path
  end

  def test_trains_again_into_an_adapter_it_saved_before
    output = File.join(@workdir, 'adapter')
    train(output_dir: output)

    assert_equal output, train(output_dir: output).path
  end

  def test_resumes_into_the_output_dir_of_an_interrupted_run
    output = File.join(@workdir, 'interrupted')
    FileUtils.mkdir_p(File.join(output, '.trainer', 'checkpoint-1'))

    assert_equal output, train(output_dir: output, checkpoints: true, resume: true).path
  end

  def test_rejects_resume_without_an_explicit_output_dir
    error = assert_raises(RPEFT::ConfigurationError) {
      RPEFT::LoRA.train(model: 'fake/model', dataset: @dataset, resume: true)
    }

    assert_match(/output_dir/, error.message)
    assert_empty @backend.calls
  end

  def test_sends_the_eval_dataset_path_when_given
    eval_file = File.join(@workdir, 'eval.jsonl')
    File.write(eval_file, %({"text":"User: bye\\nAssistant: goodbye"}\n))

    adapter = train(eval_dataset: eval_file)

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    assert_equal eval_file, config['eval_dataset_path']
    assert_in_delta 2.75, adapter.metadata.dig('training', 'eval_loss')
  end

  def test_omits_the_eval_dataset_path_by_default
    adapter = train

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    refute config.key?('eval_dataset_path')
    assert_nil adapter.metadata.dig('training', 'eval_loss')
  end

  def test_rejects_an_eval_dataset_in_a_different_format
    eval_file = File.join(@workdir, 'eval.jsonl')
    File.write(eval_file, %({"messages":[{"role":"user","content":"hi"}]}\n))

    error = assert_raises(RPEFT::ConfigurationError) { train(eval_dataset: eval_file) }

    assert_match(/eval_dataset format/, error.message)
  end

  def test_removes_the_temporary_copy_of_a_rejected_eval_dataset
    before = Dir.glob(File.join(Dir.tmpdir, 'rpeft-dataset-*'))

    assert_raises(RPEFT::ConfigurationError) do
      train(eval_dataset: [{messages: [{role: 'user', content: 'hi'}]}])
    end
    assert_empty Dir.glob(File.join(Dir.tmpdir, 'rpeft-dataset-*')) - before
  end

  def test_trains_from_an_array_of_records
    RPEFT::LoRA.train(
      model: 'fake/model',
      dataset: [{text: 'from memory'}],
      output_dir: File.join(@workdir, 'adapter')
    )

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    assert_equal 'from memory', JSON.parse(@backend.datasets[config['dataset_path']].first)['text']
  end

  def test_sends_the_text_dataset_format_by_default
    train

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    assert_equal 'text', config['dataset_format']
  end

  def test_sends_the_messages_dataset_format_and_the_original_file
    File.write(@dataset, %({"messages":[{"role":"user","content":"hi"}]}\n))

    train

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    assert_equal 'messages', config['dataset_format']
    assert_equal @dataset, config['dataset_path']
  end

  def test_records_the_dataset_format_in_the_metadata
    File.write(@dataset, %({"instruction":"Say hi","output":"hi"}\n))

    adapter = train

    # The user's format, not the completion format instruction records reach the backend in.
    assert_equal 'instruction', adapter.metadata.dig('training', 'dataset_format')
    assert_equal 'instruction', RPEFT::LoRA::Adapter.load(adapter.path).metadata.dig('training', 'dataset_format')
  end

  def test_trains_from_an_instruction_dataset
    File.write(@dataset, %({"instruction":"Say hi","output":"hi"}\n))

    train

    _name, config = @backend.calls.find { |call| call.first == :train_lora }
    first = JSON.parse(@backend.datasets[config['dataset_path']].first)

    assert_equal 'completion', config['dataset_format']
    assert_equal "### Instruction:\nSay hi\n\n### Response:\n", first['prompt']
    assert_equal 'hi', first['completion']
  end

  def test_trains_on_the_answers_alone_by_default
    adapter = train

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    refute config['train_on_prompt']
    refute adapter.metadata.dig('training', 'train_on_prompt')
  end

  def test_trains_on_the_prompts_too_when_asked
    adapter = train(train_on_prompt: true)

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    assert config['train_on_prompt']
    assert adapter.metadata.dig('training', 'train_on_prompt')
  end

  def test_trains_unquantized_by_default
    adapter = train

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    assert_nil config['quantization']
    assert_nil adapter.metadata.dig('training', 'quantization')
  end

  def test_loads_the_base_model_quantized_when_asked
    adapter = train(quantization: :nf4)

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    assert_equal 'nf4', config['quantization']
    assert_equal 'nf4', adapter.metadata.dig('training', 'quantization')
    assert_equal 'nf4', RPEFT::LoRA::Adapter.load(adapter.path).metadata.dig('training', 'quantization')
  end

  def test_rejects_an_unknown_quantization
    [:int8, 'nf4', true].each do |quantization|
      error = assert_raises(RPEFT::ConfigurationError) { train(quantization: quantization) }

      assert_match(/quantization must be nil or one of :nf4/, error.message)
    end
    assert_empty @backend.calls
  end

  def test_rejects_a_non_boolean_train_on_prompt
    error = assert_raises(RPEFT::ConfigurationError) { train(train_on_prompt: 'yes') }

    assert_match(/train_on_prompt/, error.message)
    assert_empty @backend.calls
  end

  def test_records_the_examples_the_backend_skipped
    response = FakeBackend.new.train_lora(
      {'output_dir' => 'x', 'base_model' => 'fake/model', 'device' => 'cpu'}
    ).merge('skipped_examples' => 3, 'eval_skipped_examples' => 1)
    RPEFT.backend = FakeBackend.new(responses: {train_lora: response})

    adapter = train(device: :cpu)

    assert_equal 3, adapter.metadata.dig('training', 'skipped_examples')
    assert_equal 1, adapter.metadata.dig('training', 'eval_skipped_examples')
  end

  def test_yields_the_progress_of_each_logged_step
    seen = []

    train do |progress|
      seen << progress
    end

    assert_equal [2, 4, 4], seen.map(&:step)
    assert_equal [4, 4, 4], seen.map(&:total_steps)
    assert_in_delta 0.5, seen.first.epoch
    assert_in_delta 3.0, seen.first.loss
    assert_in_delta 0.0002, seen.first.learning_rate
    assert_nil seen.first.eval_loss
    assert_in_delta 2.75, seen.last.eval_loss
    assert_nil seen.last.loss
    assert_predicate seen.first, :frozen?
  end

  def test_records_the_history_with_or_without_a_block
    without_block = train
    with_block = train(output_dir: File.join(@workdir, 'other')) { |_progress| nil }

    assert_equal FakeBackend::HISTORY, without_block.metadata.dig('training', 'history')
    assert_equal FakeBackend::HISTORY, with_block.metadata.dig('training', 'history')
  end

  def test_raises_what_the_block_raised_and_stops_the_run
    calls = 0

    error = assert_raises(ArgumentError) {
      train do |_progress|
        calls += 1
        raise ArgumentError, 'from the block'
      end
    }

    assert_equal 'from the block', error.message
    assert_equal 1, calls
    refute_path_exists File.join(@workdir, 'adapter', 'rpeft_metadata.json')
  end

  def test_an_interrupt_in_the_block_ends_the_run
    assert_raises(Interrupt) do
      train { |_progress| raise Interrupt }
    end
  end

  def test_a_failing_backend_still_raises_its_own_error_when_a_block_is_given
    RPEFT.backend = FakeBackend.new(error: RPEFT::TrainingError.new('boom'))

    error = assert_raises(RPEFT::TrainingError) {
      train(device: :cpu) { |_progress| nil }
    }

    assert_equal 'boom', error.message
  end

  def test_accepts_an_instruction_eval_dataset_for_a_text_dataset
    eval_file = File.join(@workdir, 'eval.jsonl')
    File.write(eval_file, %({"instruction":"Say bye","output":"bye"}\n))

    train(eval_dataset: eval_file)

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    assert_equal 'text', config['dataset_format']
    assert_equal 'completion', config['eval_dataset_format']
  end

  def test_removes_the_temporary_copy_of_in_memory_records_after_training
    RPEFT::LoRA.train(
      model: 'fake/model',
      dataset: [{text: 'from memory'}],
      output_dir: File.join(@workdir, 'adapter')
    )

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    refute File.exist?(File.dirname(config['dataset_path']))
  end

  def test_removes_the_normalized_copy_of_an_instruction_dataset_but_keeps_the_source
    File.write(@dataset, %({"instruction":"Say hi","output":"hi"}\n))

    train

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    refute File.exist?(File.dirname(config['dataset_path']))
    assert_path_exists @dataset
  end

  def test_removes_the_temporary_copy_when_training_fails
    failing = FakeBackend.new(error: RPEFT::TrainingError.new('boom'))
    RPEFT.backend = failing

    assert_raises(RPEFT::TrainingError) do
      RPEFT::LoRA.train(model: 'fake/model', dataset: [{text: 'x'}], output_dir: File.join(@workdir, 'adapter'), device: :cpu)
    end
    refute File.exist?(File.dirname(failing.datasets.keys.first))
  end

  def test_early_stopping_patience_reaches_the_backend_and_the_metadata
    adapter = train(eval_dataset: @dataset, epochs: 4, early_stopping_patience: 2)

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    assert_equal 2, config['early_stopping_patience']
    assert_equal [2, 1, 4, false], adapter.metadata['training'].values_at('early_stopping_patience', 'best_epoch', 'completed_epochs', 'stopped_early')

    adapter = train(output_dir: File.join(@workdir, 'plain'))

    assert_equal [nil, nil, nil], adapter.metadata['training'].values_at('early_stopping_patience', 'best_epoch', 'stopped_early')
  end

  def test_eval_split_reaches_the_backend_and_the_metadata
    adapter = train(eval_split: 0.25, early_stopping_patience: 1)

    assert_in_delta 0.25, @backend.calls.last.last['eval_split']
    assert_nil @backend.calls.last.last['eval_dataset_path']
    assert_equal [0.25, 1, nil], adapter.metadata['training'].values_at('eval_split', 'eval_examples', 'eval_skipped_examples')
  end

  def test_refuses_an_eval_split_that_is_no_share_or_beside_an_eval_dataset
    [0.0, 1.0, 1.5, -0.1, Float::NAN, 1, '0.1', true].each do |eval_split|
      error = assert_raises(RPEFT::ConfigurationError) { train(eval_split: eval_split) }
      assert_match(/eval_split must be a Float between 0.0 and 1.0/, error.message)
    end
    error = assert_raises(RPEFT::ConfigurationError) { train(eval_split: 0.1, eval_dataset: @dataset) }
    assert_match(/cannot be combined with an eval_dataset:/, error.message)
    assert_empty @backend.calls
  end

  def test_refuses_an_early_stopping_it_cannot_do_before_reaching_the_backend
    [0, -1, 1.5, '2', true].each do |patience|
      error = assert_raises(RPEFT::ConfigurationError) { train(eval_dataset: @dataset, early_stopping_patience: patience) }
      assert_match(/must be a positive Integer/, error.message)
    end
    error = assert_raises(RPEFT::ConfigurationError) { train(early_stopping_patience: 2) }
    assert_match(/requires an eval_dataset:/, error.message)
    error = assert_raises(RPEFT::ConfigurationError) {
      train(eval_dataset: @dataset, early_stopping_patience: 2, output_dir: File.join(@workdir, 'resumed'), resume: true)
    }
    assert_match(/cannot be combined with resume: true/, error.message)
    assert_empty @backend.calls
  end

  def test_memory_options_reach_the_backend_and_the_metadata
    adapter = train(eval_dataset: @dataset, batch_size: 1, gradient_accumulation_steps: 4, gradient_checkpointing: true)

    _name, config = @backend.calls.find { |call| call.first == :train_lora }

    assert_equal [1, 4, true], config.values_at('batch_size', 'gradient_accumulation_steps', 'gradient_checkpointing')
    assert_equal [4, true, 1], adapter.metadata['training'].values_at('gradient_accumulation_steps', 'gradient_checkpointing', 'eval_batch_size')

    adapter = train(output_dir: File.join(@workdir, 'plain'))

    assert_equal [1, nil], @backend.calls.last.last.values_at('gradient_accumulation_steps', 'gradient_checkpointing')
    assert_equal [1, false, nil], adapter.metadata['training'].values_at('gradient_accumulation_steps', 'gradient_checkpointing', 'eval_batch_size')
  end

  def test_refuses_memory_options_it_cannot_take_before_reaching_the_backend
    [0, -1, 1.5, '2', nil].each do |steps|
      error = assert_raises(RPEFT::ConfigurationError) { train(gradient_accumulation_steps: steps) }
      assert_match(/gradient_accumulation_steps must be a positive Integer/, error.message)
    end
    ['true', 1, :on].each do |value|
      error = assert_raises(RPEFT::ConfigurationError) { train(gradient_checkpointing: value) }
      assert_match(/gradient_checkpointing must be nil, true, or false/, error.message)
    end
    error = assert_raises(RPEFT::ConfigurationError) {
      train(eval_dataset: @dataset, early_stopping_patience: 1, gradient_accumulation_steps: 2, output_dir: File.join(@workdir, 'resumed'), resume: true)
    }
    assert_match(/cannot be combined with resume: true/, error.message)
    assert_empty @backend.calls
  end

  def test_failed_training_removes_its_temporary_adapter_directory
    RPEFT.backend = FakeBackend.new(error: RPEFT::TrainingError.new('boom'))
    before = Dir.glob(File.join(Dir.tmpdir, 'rpeft-adapter-*'))

    assert_raises(RPEFT::TrainingError) do
      RPEFT::LoRA.train(model: 'fake/model', dataset: @dataset, device: :cpu)
    end
    assert_empty Dir.glob(File.join(Dir.tmpdir, 'rpeft-adapter-*')) - before
  end

  def test_interrupted_training_removes_its_temporary_adapter_directory_only
    before = Dir.glob(File.join(Dir.tmpdir, 'rpeft-adapter-*'))
    output = File.join(@workdir, 'adapter')

    assert_raises(Interrupt) do
      RPEFT::LoRA.train(model: 'fake/model', dataset: @dataset, device: :cpu) { raise Interrupt }
    end
    assert_empty Dir.glob(File.join(Dir.tmpdir, 'rpeft-adapter-*')) - before

    assert_raises(Interrupt) do
      RPEFT::LoRA.train(model: 'fake/model', dataset: @dataset, output_dir: output, device: :cpu) { raise Interrupt }
    end
    assert_path_exists output
  end

  def test_failed_training_keeps_an_explicit_output_dir_for_resuming
    RPEFT.backend = FakeBackend.new(error: RPEFT::TrainingError.new('boom'))
    output = File.join(@workdir, 'adapter')

    assert_raises(RPEFT::TrainingError) do
      train(output_dir: output, device: :cpu)
    end
    assert_path_exists output
  end

  def test_keeps_the_temporary_copy_of_a_dataset_object_given_by_the_caller
    dataset = RPEFT::Dataset.from_records([{text: 'reused'}])

    RPEFT::LoRA.train(model: 'fake/model', dataset: dataset, output_dir: File.join(@workdir, 'adapter'))

    assert_path_exists dataset.path
  ensure
    dataset&.discard
  end

  def test_raises_when_the_dataset_lines_lack_a_text_key
    File.write(@dataset, %({"prompt":"hi"}\n))

    error = assert_raises(RPEFT::DatasetError) { train }

    assert_match(/"text"/, error.message)
  end

  def test_changes_no_file_through_a_link_in_the_output_directory
    Dir.mktmpdir('rpeft_test') do |dir|
      other = File.join(dir, 'other.json')
      output = File.join(dir, 'adapter')
      %i(symlink link).each do |kind|
        FileUtils.rm_rf(output)
        FileUtils.mkdir_p(output)
        File.write(other, 'keep')
        File.write(File.join(output, 'adapter_config.json'), '{}')
        File.public_send(kind, other, File.join(output, 'rpeft_metadata.json'))

        error = assert_raises(RPEFT::ConfigurationError, kind) { RPEFT::LoRA.train(model: 'fake/base', dataset: [{text: 'a'}], output_dir: output, device: :cpu) }

        assert_match(/holds a link/, error.message)
        assert_equal 'keep', File.read(other)
      end
      refute_includes @backend.calls.map(&:first), :train_lora
    end
  end

  private

  def train(**options, &block)
    RPEFT::LoRA.train(
      model: 'fake/model', dataset: @dataset, output_dir: File.join(@workdir, 'adapter'), **options, &block
    )
  end
end
