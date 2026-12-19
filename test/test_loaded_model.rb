# frozen_string_literal: true

require 'test_helper'

class TestLoadedModel < RPEFTTest
  # A backend whose call waits until the test has raised into the thread making it, and which then goes on as Python
  # does: the call finishes whatever was raised meanwhile.
  class WaitingBackend < FakeBackend
    def initialize(waiting_for)
      super()
      @waiting_for = waiting_for
      @entered = Queue.new
      @go = Queue.new
    end

    def wait_until_entered
      @entered.pop
    end

    def continue
      @go.push(true)
    end

    def record(name, argument)
      super
      return unless name == @waiting_for

      @entered.push(true)
      @go.pop
    end
  end

  def test_open_loads_the_model_once_for_many_generations
    loaded = RPEFT::Model.new(path: 'fake/model').open(device: :cpu, quantization: :nf4)

    assert_equal 'fake completion', loaded.generate('User: hi', max_new_tokens: 8)
    assert_equal 'fake completion', loaded.chat([{role: 'user', content: 'hi'}], temperature: 0.7, top_p: 0.9, seed: 1)

    loaded.close

    assert_equal %i(open_model generate_loaded generate_loaded close_model), @backend.calls.map(&:first)
    opened, generated, chatted, closed = @backend.calls.map(&:last)

    assert_equal({'model' => 'fake/model', 'device' => 'cpu', 'trust_remote_code' => false, 'quantization' => 'nf4'}, opened)
    assert_equal({'handle' => 1, 'prompt' => 'User: hi', 'max_new_tokens' => 8}, generated)
    assert_equal({'handle' => 1, 'messages' => [{role: 'user', content: 'hi'}], 'max_new_tokens' => 64, 'temperature' => 0.7, 'top_p' => 0.9, 'seed' => 1}, chatted)
    assert_equal({'handle' => 1}, closed)
  end

  def test_an_adapter_opens_on_its_base_model_as_it_was_trained
    adapter = RPEFT::LoRA::Adapter.new(path: '/tmp/adapter', base_model: 'fake/base', metadata: {'training' => {'quantization' => 'nf4'}})

    adapter.open do |loaded|
      loaded.generate('User: hi')
    end

    opened = @backend.calls.first.last

    # The device is left for the backend to resolve, as resolving it in Ruby would reach Python before its thread check.
    assert_equal({'model' => 'fake/base', 'device' => 'auto', 'adapter_path' => '/tmp/adapter', 'trust_remote_code' => false, 'quantization' => 'nf4'}, opened)
    assert_raises(RPEFT::GenerationError) { RPEFT::LoRA::Adapter.new(path: '/tmp/adapter', base_model: nil).open }
  end

  def test_the_block_form_closes_the_model_and_returns_the_blocks_value
    opened = nil

    value = open_model { |loaded|
      opened = loaded
      refute_predicate loaded, :closed?
      :value
    }

    assert_equal :value, value
    assert_predicate opened, :closed?
    assert_equal %i(open_model close_model), @backend.calls.map(&:first)
  end

  def test_the_block_form_closes_the_model_however_the_block_ends
    [-> { raise ArgumentError, 'from the block' }, -> { raise Interrupt }, -> { throw :done }].each do |ending|
      opened = nil

      catch(:done) do
        open_model do |loaded|
          opened = loaded
          ending.call
        end
      rescue ArgumentError, Interrupt
        nil
      end

      assert_predicate opened, :closed?
    end
  end

  def test_closing_again_does_nothing_and_a_closed_model_generates_nothing
    loaded = open_model
    loaded.close
    loaded.close

    assert_equal(1, @backend.calls.count { |name, _| name == :close_model })
    error = assert_raises(RPEFT::ConfigurationError) { loaded.generate('User: hi') }
    assert_equal 'the model is closed', error.message
    assert_raises(RPEFT::ConfigurationError) do
      loaded.chat([{role: 'user', content: 'hi'}])
    end
    assert_equal '#<RPEFT::LoadedModel closed>', loaded.inspect
  end

  def test_a_failing_clean_up_leaves_the_model_closed
    failing = -> { raise RPEFT::GenerationError, 'out of memory' }
    loaded = open_model
    @backend.define_singleton_method(:close_model) do |_config|
      failing.call
    end

    assert_raises(RPEFT::GenerationError) do
      loaded.close
    end
    assert_predicate loaded, :closed?

    # In the block form it is raised too, but never in place of what the block raised.
    assert_raises(RPEFT::GenerationError) do
      open_model { nil }
    end
    error = nil
    _out, err = capture_io {
      error = assert_raises(ArgumentError) { open_model { raise ArgumentError, 'from the block' } }
    }

    assert_equal 'from the block', error.message
    assert_match(/cleaning up after the closed model failed: "out of memory"/, err)
  end

  def test_an_interrupt_while_opening_or_closing_waits_until_the_model_is_closed
    %i(open_model close_model).each do |waiting_for|
      backend = WaitingBackend.new(waiting_for)
      RPEFT.backend = backend
      opened = []
      thread = Thread.new do
        Thread.current.report_on_exception = false
        open_model { |loaded| opened << loaded }
      end
      backend.wait_until_entered
      thread.raise(Interrupt)
      backend.continue

      assert_raises(Interrupt) do
        thread.join
      end
      assert_equal 1, backend.calls.count { |name, _| name == :close_model }, waiting_for.to_s
      opened.each { |loaded| assert_predicate loaded, :closed? }
    end
  end

  def test_an_interrupt_during_an_explicit_close_waits_until_the_model_is_closed
    backend = WaitingBackend.new(:close_model)
    RPEFT.backend = backend
    loaded = open_model
    thread = Thread.new do
      Thread.current.report_on_exception = false
      loaded.close
    end
    backend.wait_until_entered
    thread.raise(Interrupt)
    backend.continue

    assert_raises(Interrupt) do
      thread.join
    end
    assert_equal(1, backend.calls.count { |name, _| name == :close_model })
    assert_predicate loaded, :closed?
  end

  def test_a_loaded_model_cannot_be_copied
    loaded = open_model

    assert_raises(TypeError) do
      loaded.dup
    end
    assert_raises(TypeError) { loaded.clone }
  end

  def test_invalid_arguments_reach_no_backend
    model = RPEFT::Model.new(path: 'fake/model')

    assert_raises(RPEFT::ConfigurationError) do
      model.open(device: :tpu)
    end
    assert_raises(RPEFT::ConfigurationError) do
      model.open(quantization: :int8)
    end
    assert_empty @backend.calls

    loaded = open_model
    assert_raises(RPEFT::ConfigurationError) do
      loaded.generate('')
    end
    assert_raises(RPEFT::ConfigurationError) do
      loaded.generate('hi', max_new_tokens: 0)
    end
    assert_raises(RPEFT::ConfigurationError) do
      loaded.chat([])
    end
    assert_equal %i(open_model), @backend.calls.map(&:first)
  end

  def test_the_model_keeps_the_backend_it_was_opened_with
    loaded = open_model
    RPEFT.backend = FakeBackend.new

    loaded.generate('User: hi')

    assert_equal(1, @backend.calls.count { |name, _| name == :generate_loaded })
  end

  private

  def open_model(&block)
    RPEFT::Model.new(path: 'fake/model').open(&block)
  end
end
