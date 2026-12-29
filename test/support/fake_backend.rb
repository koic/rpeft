# frozen_string_literal: true

# Test double for the backend seam (see RPEFT::Backend). Records
# every call in #calls, returns canned responses that can be
# overridden per method via responses:, and raises error: when set.
class FakeBackend
  # datasets maps each dataset path passed to train_lora to its lines at call time, because RPEFT removes
  # its temporary copies once training returns.
  REVISION = ('0123456789' * 4).freeze

  attr_reader :calls, :datasets

  def initialize(responses: {}, error: nil)
    @responses = responses
    @error = error
    @calls = []
    @datasets = {}
  end

  def self.healthy_diagnostics
    {
      'python' => {'executable' => '/usr/bin/python3', 'version' => '3.12.4'},
      'backend_version' => RPEFT::VERSION,
      'libraries' => {
        'torch' => {'installed' => true, 'version' => '2.6.0', 'minimum' => '2.6', 'outdated' => false},
        'transformers' => {'installed' => true, 'version' => '5.6.0', 'minimum' => '5.6', 'outdated' => false},
        'peft' => {'installed' => true, 'version' => '0.12.0'},
        'datasets' => {'installed' => true, 'version' => '2.21.0'},
        'accelerate' => {'installed' => true, 'version' => '0.33.0'}
      },
      'device' => {
        'cuda' => {'available' => false, 'device_name' => nil},
        'mps' => {'available' => true, 'built' => true},
        'recommended' => 'mps'
      }
    }
  end

  # The steps a run reports, as the real backend does: each to the block as it happens, and all in the result.
  # What the block raises ends the run and reaches the caller, as it does with the real backend.
  HISTORY = [
    {'step' => 2, 'epoch' => 0.5, 'loss' => 3.0, 'learning_rate' => 0.0002},
    {'step' => 4, 'epoch' => 1.0, 'loss' => 2.0, 'learning_rate' => 0.0001},
    {'step' => 4, 'epoch' => 1.0, 'eval_loss' => 2.75}
  ].freeze

  def train_lora(config, detached: false) # rubocop:disable Lint/UnusedMethodArgument
    [config['dataset_path'], config['eval_dataset_path']].compact.each do |path|
      @datasets[path] = File.readlines(path) if File.file?(path)
    end
    record(:train_lora, config)
    HISTORY.each { |entry| yield(entry.merge('total_steps' => 4)) } if block_given?
    @responses.fetch(:train_lora) do
      {
        'adapter_path' => config['output_dir'],
        'base_model' => config['base_model'],
        'device' => config['device'],
        'dtype' => 'float32',
        'train_runtime_seconds' => 1.5,
        'final_loss' => 2.5,
        'eval_loss' => config['eval_dataset_path'] || config['eval_split'] ? 2.75 : nil,
        'num_examples' => 4,
        'base_model_revision' => REVISION,
        'unknown_provenance' => [],
        'skipped_examples' => 0,
        'eval_skipped_examples' => config['eval_dataset_path'] ? 0 : nil,
        'eval_examples' => config['eval_dataset_path'] || config['eval_split'] ? 1 : nil,
        'steps' => 4,
        'trainable_params' => 8192,
        'total_params' => 100_000,
        'history' => HISTORY,
        'quantization' => config['quantization'],
        'completed_epochs' => config['epochs'],
        'gradient_accumulation_steps' => config.fetch('gradient_accumulation_steps', 1),
        'gradient_checkpointing' => config['gradient_checkpointing'] == true || (config['gradient_checkpointing'].nil? && !config['quantization'].nil?),
        'eval_batch_size' => eval_batch_size(config),
        'best_epoch' => config['early_stopping_patience'] && 1,
        'stopped_early' => config['early_stopping_patience'] && false,
        'effective_config' => effective_config(config)
      }
    end
  end

  def merge_lora(config)
    record(:merge_lora, config)
    @responses.fetch(:merge_lora) do
      {
        'model_path' => config['output_dir'],
        'base_model' => config['base_model'] || 'fake/base',
        'dtype' => 'float32'
      }
    end
  end

  # Writes the files given as the response, contents by name, as the real backend writes those of the repository.
  def download_adapter(config)
    record(:download_adapter, config)
    files = @responses.fetch(:download_adapter) { HUB_ADAPTER }
    files.each do |name, content|
      File.write(File.join(config['output_dir'], name), content)
    end
    {'path' => config['output_dir'], 'commit' => 'abc123'}
  end

  def push_to_hub(config)
    record(:push_to_hub, config)
    @responses.fetch(:push_to_hub) do
      {'url' => "https://huggingface.co/#{config['repo_id']}", 'private' => config['private'], 'commit' => 'abc123'}
    end
  end

  def generate(config, &on_text)
    record(:generate, config)
    result = @responses.fetch(:generate) {
      {
        'completion' => 'fake completion',
        'model' => config['model'],
        'device' => config['device'],
        'new_tokens' => 2
      }
    }
    write(result, &on_text)
  end

  HUB_ADAPTER = {
    'adapter_config.json' => %({"peft_type":"LORA","base_model_name_or_path":"hub/base","r":8}),
    'adapter_model.safetensors' => 'weights',
    'rpeft_metadata.json' => %({"kind":"lora_adapter","base_model":"hub/base","lora":{"rank":8}})
  }.freeze

  # Two examples, each answered as the real backend does: to the block as it is done.
  EXAMPLES = [
    {'expected' => 'yes', 'fine_tuned' => 'yes', 'baseline' => 'no'},
    {'expected' => 'two', 'fine_tuned' => " two\n", 'baseline' => 'two'}
  ].freeze

  def evaluate(config)
    @datasets[config['dataset_path']] = File.readlines(config['dataset_path']) if File.file?(config['dataset_path'].to_s)
    record(:evaluate, config)
    examples = @responses.fetch(:evaluate_examples, EXAMPLES)
    examples.each.with_index(1) do |example, number|
      yield(
        'number' => number, 'total' => examples.size, 'prompt' => "prompt #{number}", 'expected' => example['expected'],
        'fine_tuned' => {'text' => example['fine_tuned'], 'new_tokens' => 3, 'cut_off' => false},
        'baseline' => {'text' => example['baseline'], 'new_tokens' => 256, 'cut_off' => true}
      )
    end
    {'examples' => examples.size, 'device' => config['device'], 'base_model_revision' => REVISION}
  end

  def check_dataset(config)
    config.values_at('dataset_path', 'eval_dataset_path').compact.each do |path|
      @datasets[path] = File.readlines(path) if File.file?(path)
    end
    record(:check_dataset, config)
    result = @responses.fetch(:check_dataset) {
      records = File.file?(config['dataset_path'].to_s) ? File.readlines(config['dataset_path']).count { |line| !line.strip.empty? } : 0
      {'records' => records, 'kept' => records, 'tokens' => {'min' => 10, 'median' => 20, 'max' => 30},
       'errors' => [], 'error_count' => 0, 'skipped' => [], 'skipped_count' => 0}
    }
    {'warnings' => [], 'warning_counts' => {}}.merge(result)
  end

  def chat_format(config)
    record(:chat_format, config)
    @responses.fetch(:chat_format) { {'chat_template' => true, 'end_of_turn' => '<|im_end|>'} }
  end

  def open_model(config)
    record(:open_model, config)
    @responses.fetch(:open_model) { {'handle' => @calls.count { |name, _| name == :open_model }, 'device' => config['device']} }
  end

  def generate_loaded(config, &on_text)
    record(:generate_loaded, config)
    write(@responses.fetch(:generate_loaded) { {'completion' => 'fake completion', 'new_tokens' => 2} }, &on_text)
  end

  def close_model(config)
    record(:close_model, config)
    {}
  end

  def detect_device(config = {})
    record(:detect_device, config)
    @responses.fetch(:detect_device) do
      {'device' => 'cpu', 'dtype' => 'float32', 'reason' => 'cpu fallback', 'device_name' => nil}
    end
  end

  def diagnostics
    record(:diagnostics, nil)
    @responses.fetch(:diagnostics) { self.class.healthy_diagnostics }
  end

  private

  # A character at a time, so that nothing can rely on where a piece ends.
  def write(result, &on_text)
    result['completion'].each_char(&on_text) if on_text
    result
  end

  # As the backend chooses it; see python/rpeft_backend/_training.py.
  def eval_batch_size(config)
    return nil unless config['eval_dataset_path'] || config['eval_split']
    return 8 unless config.fetch('gradient_accumulation_steps', 1) > 1 || config['gradient_checkpointing'] == true

    [8, config['batch_size']].min
  end

  def record(name, argument)
    raise @error if @error

    @calls << [name, argument]
  end

  # As PEFT resolves them for a model such as Llama.
  def layers(target_modules)
    target_modules == 'all-linear' ? %w(down_proj gate_proj k_proj o_proj q_proj up_proj v_proj) : target_modules || %w(q_proj v_proj)
  end

  def effective_config(config)
    effective = config.dup
    lora = (config['lora'] || {}).dup
    if config['adapter_path']
      source = JSON.parse(File.read(File.join(config['adapter_path'], 'adapter_config.json')))
      lora = {'r' => source['r'], 'alpha' => source['lora_alpha'], 'dropout' => source['lora_dropout'], 'target_modules' => source['target_modules']}
    end
    lora['target_modules'] = layers(lora['target_modules'])
    effective['lora'] = lora
    effective
  end
end
