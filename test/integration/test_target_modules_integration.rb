# frozen_string_literal: true

require 'digest'
require 'test_helper'

# The layers an adapter trains by default, of tiny models on CPU; see test_lora_integration.rb for what the environment needs.
class TestTargetModulesIntegration < Minitest::Test
  TINY_LLAMA = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
  TINY_QWEN2 = 'trl-internal-testing/tiny-Qwen2ForCausalLM-2.5'
  LINEAR = %w(down_proj gate_proj k_proj o_proj q_proj up_proj v_proj).freeze
  RECORDS = Array.new(8) { |i| {instruction: "Question number #{i}", output: "Answer #{i}"} }.freeze
  MESSAGES = Array.new(8) { |i| {messages: [{role: 'user', content: "Question #{i}"}, {role: 'assistant', content: 'Yes.'}]} }.freeze
  RUN = {rank: 2, epochs: 2, batch_size: 2, max_length: 64, device: :cpu, checkpoints: true}.freeze

  def setup
    skip('set RPEFT_INTEGRATION=1 to run integration tests') unless ENV['RPEFT_INTEGRATION'] == '1'

    RPEFT.backend = nil
    RPEFT.check
    @workdir = File.realpath(Dir.mktmpdir('rpeft_integration'))
  end

  def teardown
    RPEFT.backend = nil
    FileUtils.remove_entry(@workdir) if @workdir
  end

  def test_trains_every_linear_layer_but_the_output_by_default
    [TINY_LLAMA, TINY_QWEN2].each do |model|
      adapter = train('all', model: model)

      assert_equal LINEAR, layers(adapter.path), model
      assert_equal(LINEAR, adapter.target_modules.map { |name| name.split('.').last }.uniq.sort)
      assert_equal %w(q_proj v_proj), layers(train('peft', model: model, target_modules: nil).path), model
    end
  end

  # With as many layers of other names, the Trainer would go on with weights as they were drawn.
  def test_resumes_only_with_the_layers_the_run_began_with
    {'before' => [{target_modules: nil}, {}], 'after' => [{}, {target_modules: nil}], 'rank' => [{}, {rank: 4}],
     'names' => [{target_modules: %w(q_proj v_proj)}, {target_modules: %w(k_proj v_proj)}]}.each do |name, (begun, other)|
      interrupt(name, **begun)
      before = contents(name)
      steps = 0
      error = assert_raises(RPEFT::TrainingError, name) { train(name, resume: true, **other) { steps += 1 } }

      assert_match(/trains other layers or tokens, or another rank.*target_modules: nil/m, error.message)
      assert_equal [before, 0], [contents(name), steps], name
      assert_equal 2, train(name, resume: true, **begun).metadata.dig('training', 'completed_epochs')
    end
  end

  # To the weights of a run that was not interrupted, by the updates that were left.
  def test_resumes_with_the_same_layers_however_they_are_named
    whole = train('whole', eval_dataset: RECORDS.first(2))
    {'short' => ['all-linear', LINEAR], 'long' => [LINEAR, 'all-linear']}.each do |name, (begun, resumed)|
      interrupt(name, target_modules: begun)

      assert_goes_on_to(whole, name, target_modules: resumed)
    end

    # Saved with rows of the end of a turn beside the layers.
    chat = {dataset: MESSAGES, model: base_style_qwen2}
    whole = train('whole-chat', eval_dataset: MESSAGES.first(2), **chat)

    refute_empty rows(whole.path)

    interrupt('chat', **chat)

    assert_goes_on_to(whole, 'chat', **chat)
  end

  # The rows of two tokens have the same names and shapes.
  def test_resumes_only_with_the_tokens_the_run_began_with
    chat = {dataset: MESSAGES, model: base_style_qwen2}
    interrupt('tokens', **chat)
    file = Dir.glob(File.join(@workdir, 'tokens', '.trainer', 'checkpoint-*', 'adapter_config.json')).first
    config = JSON.parse(File.read(file))
    rows = config['trainable_token_indices']
    config['trainable_token_indices'] = rows.is_a?(Hash) ? rows.transform_values { |tokens| tokens.map(&:pred) } : rows.map(&:pred)
    File.write(file, JSON.generate(config))
    error = assert_raises(RPEFT::TrainingError) { train('tokens', resume: true, **chat) }

    assert_match(/trains other layers or tokens/, error.message)
  end

  def test_an_architecture_whose_linear_layers_cannot_all_be_trained_needs_names
    model = tiny('Mamba', hidden_size: 16, num_hidden_layers: 1, state_size: 4)
    error = assert_raises(RPEFT::TrainingError) { train('mamba', model: model) }

    assert_match(/cannot tell by itself which layers of mamba models.*Give target_modules:/m, error.message)
    assert_equal %w(x_proj), layers(train('mamba-names', model: model, target_modules: %w(x_proj)).path)
  end

  # PEFT trains its experts as one weight, which takes no dropout, and finds no layers of its own either.
  def test_a_mixture_of_experts_needs_names
    model = tiny('Mixtral', hidden_size: 16, intermediate_size: 32, num_hidden_layers: 1, num_attention_heads: 2, num_key_value_heads: 2, num_local_experts: 2, max_position_embeddings: 128)
    [{}, {target_modules: nil}].each do |options|
      error = assert_raises(RPEFT::TrainingError) { train('experts', model: model, **options) }

      assert_match(/cannot tell by itself which layers of mixtral models.*such as q_proj and v_proj/m, error.message)
    end

    adapter = train('named', model: model, target_modules: %w(q_proj v_proj))
    further = adapter.train(dataset: RECORDS, output_dir: File.join(@workdir, 'further'), epochs: 1, batch_size: 2, max_length: 64, device: :cpu)

    assert_equal %w(q_proj v_proj), layers(further.path)
  end

  private

  def train(name, model: TINY_LLAMA, dataset: RECORDS, **options, &block)
    RPEFT::LoRA.train(model: model, dataset: dataset, output_dir: File.join(@workdir, name), **RUN, **options, &block)
  end

  def interrupt(name, **options)
    assert_raises(ArgumentError) do
      train(name, eval_dataset: options.fetch(:dataset, RECORDS).first(2), **options) { |progress| raise ArgumentError if progress.eval_loss }
    end
    assert_path_exists File.join(@workdir, name, '.trainer', 'checkpoint-4')
  end

  def assert_goes_on_to(whole, name, **options)
    steps = []
    resumed = train(name, resume: true, eval_dataset: options.fetch(:dataset, RECORDS).first(2), **options) { |progress| steps << progress.step }
    PyCall.exec(<<~PYTHON)
      def rpeft_test_apart(left, right):
          from safetensors.torch import load_file
          a, b = load_file(left + "/adapter_model.safetensors"), load_file(right + "/adapter_model.safetensors")
          return max(float((a[name] - b[name]).abs().max()) for name in a) if a.keys() == b.keys() else None
    PYTHON
    apart = PyCall.eval('rpeft_test_apart').call(whole.path, resumed.path)

    assert_operator steps.min, :>, 4, name
    assert_operator apart, :<, 1e-5, name
  end

  # Of trained tokens.
  def rows(path)
    header(path).keys.grep(/trainable_tokens/)
  end

  def header(path)
    JSON.parse(File.open(File.join(path, 'adapter_model.safetensors'), 'rb') { |io| io.read(io.read(8).unpack1('Q<')) })
  end

  # With a tokenizer that ends a text by another token than a turn, so that the end of a turn is trained.
  def base_style_qwen2
    path = File.join(@workdir, 'base-style-qwen2')
    transformers = PyCall.import_module('transformers')
    tokenizer = transformers.AutoTokenizer.from_pretrained(TINY_QWEN2)
    tokenizer.eos_token = '<|endoftext|>'
    tokenizer.save_pretrained(path)
    model = transformers.AutoModelForCausalLM.from_pretrained(TINY_QWEN2, tie_word_embeddings: false)
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.save_pretrained(path)
    path
  end

  def contents(name)
    files = Dir.glob('**/*', File::FNM_DOTMATCH, base: File.join(@workdir, name)).select { |path| File.file?(File.join(@workdir, name, path)) }
    files.to_h { |path| [path, Digest::SHA256.file(File.join(@workdir, name, path)).hexdigest] }
  end

  def layers(path)
    header(path).keys.grep(/lora_A/).map { |name| name[/([^.]+)\.lora_A/, 1] }.uniq.sort
  end

  # Random weights and the tokenizer of the tiny Llama.
  def tiny(architecture, **config)
    path = File.join(@workdir, "base-#{architecture}")
    transformers = PyCall.import_module('transformers')
    tokenizer = transformers.AutoTokenizer.from_pretrained(TINY_LLAMA)
    tokenizer.save_pretrained(path)
    config = transformers.public_send("#{architecture}Config").new(vocab_size: PyCall.len(tokenizer), **config)
    transformers.AutoModelForCausalLM.from_config(config).save_pretrained(path)
    path
  end
end
