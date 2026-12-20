# frozen_string_literal: true

require 'test_helper'
require 'rpeft/backend/python'

class TestPythonBackend < Minitest::Test
  # Stands in for Python's atexit module.
  class FakeAtexit
    attr_reader :ran

    def _run_exitfuncs
      @ran = true
    end
  end

  # Stands in for the Python side of train_lora: it calls the progress callback as Python would, where
  # an exception raised by Ruby is lost, and gives up the run when the callback answers "stop".
  class TrainingBackend < RPEFT::Backend::Python
    attr_reader :answers

    private

    def call(_name, _config, callback = nil, default_error:)
      @answers = Array.new(3) { |step|
        begin
          callback&.call(%({"step": #{step}}))
        rescue Exception # rubocop:disable Lint/RescueException
          nil
        end
      }
      raise default_error, 'training was stopped by the progress callback' if @answers.include?('stop')

      {'steps' => 3}
    end
  end

  # Stands in for the Python side of a generation: it calls back at every step, with text or without, until it is
  # told to stop, and then returns what it has, as Transformers does.
  class WritingPackage
    attr_reader :steps

    def initialize(*pieces)
      @pieces = pieces
    end

    def write(_json, on_text = nil)
      @steps = 0
      written = @pieces.take_while { |piece|
        @steps += 1
        on_text&.call(JSON.generate('text' => piece)) != 'stop'
      }
      JSON.generate('completion' => written.join)
    end
    alias generate write
    alias generate_loaded write
  end

  # Stands in for the rpeft_backend package, answering every loaded-model call with the JSON given.
  class FakePackage
    attr_reader :entered

    def initialize(answer)
      @answer = JSON.generate(answer)
      @entered = []
    end

    %i(open_model generate_loaded close_model).each do |name|
      define_method(name) do |json|
        @entered << [name, JSON.parse(json)]
        @answer
      end
    end
  end

  class LoadedBackend < RPEFT::Backend::Python
    def initialize(answer)
      super()
      @package = FakePackage.new(answer)
    end

    def entered
      @package.entered
    end

    private

    def import_backend
      @package
    end
  end

  def setup
    @workdir = Dir.mktmpdir('rpeft_test')
    @owner = RPEFT::Backend::Python.instance_variable_get(:@interpreter_owner)
  end

  def teardown
    RPEFT::Backend::Python.instance_variable_set(:@interpreter_owner, @owner)
    FileUtils.remove_entry(@workdir)
  end

  def test_train_lora_yields_each_progress_entry_as_a_hash
    backend = TrainingBackend.new
    seen = []

    result = backend.train_lora({}) { |entry| seen << entry }

    assert_equal [{'step' => 0}, {'step' => 1}, {'step' => 2}], seen
    assert_equal({'steps' => 3}, result)
    assert_equal [nil, nil, nil], backend.answers
  end

  def test_train_lora_stops_the_run_and_raises_what_the_block_raised
    backend = TrainingBackend.new
    calls = 0

    error = assert_raises(ArgumentError) {
      backend.train_lora({}) do |_entry|
        calls += 1
        raise ArgumentError, 'from the block'
      end
    }

    assert_equal 'from the block', error.message
    assert_equal 1, calls
    assert_equal %w(stop stop stop), backend.answers
  end

  def test_train_lora_stops_the_run_on_an_interrupt
    backend = TrainingBackend.new

    assert_raises(Interrupt) do
      backend.train_lora({}) { |_entry| raise Interrupt }
    end
    assert_includes backend.answers, 'stop'
  end

  def test_train_lora_stops_the_run_when_the_block_is_left_with_break
    backend = TrainingBackend.new
    calls = 0

    error = assert_raises(RPEFT::TrainingError) {
      backend.train_lora({}) do |_entry|
        calls += 1
        break
      end
    }

    assert_match(/break or throw/, error.message)
    assert_equal 1, calls
    assert_equal %w(stop stop stop), backend.answers
  end

  def test_train_lora_stops_the_run_when_the_block_is_left_with_throw
    backend = TrainingBackend.new

    error = assert_raises(RPEFT::TrainingError) {
      catch(:done) do
        backend.train_lora({}) { |_entry| throw :done }
      end
    }

    assert_match(/break or throw/, error.message)
    assert_equal %w(stop stop stop), backend.answers
  end

  def test_evaluate_stops_and_raises_what_the_block_raised
    backend = TrainingBackend.new

    assert_raises(Interrupt) do
      backend.evaluate({}) { |_entry| raise Interrupt }
    end
    assert_equal %w(stop stop stop), backend.answers
  end

  def test_evaluate_stops_when_the_block_is_left_with_break
    backend = TrainingBackend.new

    error = assert_raises(RPEFT::GenerationError) {
      backend.evaluate({}) { |_entry| break }
    }

    assert_equal 'the block was left with break or throw, which cannot pass through Python; raise an exception to end an evaluation early', error.message
    assert_equal %w(stop stop stop), backend.answers
  end

  def test_evaluate_yields_each_example_as_a_hash
    backend = TrainingBackend.new
    seen = []

    assert_equal({'steps' => 3}, backend.evaluate({}) { |entry| seen << entry })
    assert_equal [{'step' => 0}, {'step' => 1}, {'step' => 2}], seen
  end

  def test_train_lora_without_a_block_passes_no_callback
    backend = TrainingBackend.new

    assert_equal({'steps' => 3}, backend.train_lora({}))
    assert_equal [nil, nil, nil], backend.answers
  end

  def test_venv_site_packages_finds_the_site_packages_directory
    python = fake_venv_python(with_pyvenv_cfg: true)
    expected = File.join(@workdir, 'venv', 'lib', 'python3.12', 'site-packages')

    assert_equal expected, RPEFT::Backend::Python.venv_site_packages(python)
  end

  def test_venv_site_packages_returns_nil_without_pyvenv_cfg
    python = fake_venv_python(with_pyvenv_cfg: false)

    assert_nil RPEFT::Backend::Python.venv_site_packages(python)
  end

  def test_venv_site_packages_returns_nil_for_nil_path
    assert_nil RPEFT::Backend::Python.venv_site_packages(nil)
  end

  def test_default_python_prefers_the_python_environment_variable
    with_env('PYTHON' => '/opt/custom/python') do
      assert_equal '/opt/custom/python', RPEFT::Backend::Python.default_python
    end
  end

  def test_default_python_falls_back_to_the_venv_next_to_the_gemfile
    fake_dot_venv
    gemfile = File.join(@workdir, 'Gemfile')
    subdir = File.join(@workdir, 'scripts')
    FileUtils.mkdir_p(subdir)

    with_env('PYTHON' => nil, 'BUNDLE_GEMFILE' => gemfile) do
      Dir.chdir(subdir) do
        assert_equal File.join(@workdir, '.venv', 'bin', 'python'), RPEFT::Backend::Python.default_python
      end
    end
  end

  def test_default_python_ignores_a_venv_in_the_current_directory_outside_a_bundle
    fake_dot_venv

    with_env('PYTHON' => nil, 'BUNDLE_GEMFILE' => nil) do
      Dir.chdir(@workdir) do
        assert_nil RPEFT::Backend::Python.default_python
      end
    end
  end

  def test_default_python_returns_nil_without_a_venv_or_environment_variable
    with_env('PYTHON' => nil, 'BUNDLE_GEMFILE' => File.join(@workdir, 'Gemfile')) do
      assert_nil RPEFT::Backend::Python.default_python
    end
  end

  def test_a_loaded_model_call_returned_as_data_becomes_the_error_its_stage_maps_to
    backend = LoadedBackend.new('error' => {
                                  'stage' => 'model_load', 'message' => '[stage:model_load] OSError: no file',
                                  'type' => 'OSError', 'detail' => 'no file', 'traceback' => "Traceback...\n"
                                })

    error = assert_raises(RPEFT::ModelLoadError) { backend.generate_loaded('handle' => 1) }

    assert_equal 'OSError: no file', error.message
    assert_instance_of RPEFT::PythonError, error.cause
    assert_equal ['OSError', "Traceback...\n"], [error.cause.type, error.cause.traceback]
    assert_equal 'OSError: no file', Thread.new { error.cause.message }.value
  end

  def test_generation_gives_the_block_the_pieces_that_hold_text
    %i(generate generate_loaded).each do |name|
      pieces = []
      result = writing('', 'Ruby', '', ' is').public_send(name, {}) { |text| pieces << text }

      assert_equal 'Ruby is', result['completion']
      assert_equal ['Ruby', ' is'], pieces
      assert_equal 'Ruby is', writing('Ruby', ' is').public_send(name, {})['completion']
    end
  end

  def test_what_the_block_raises_ends_the_generation_and_is_raised
    %i(generate generate_loaded).each do |name|
      [ArgumentError, Interrupt].each do |error|
        backend = writing('a', 'b', 'c')

        assert_raises(error) do
          backend.public_send(name, {}) { raise error }
        end
        assert_equal 1, backend.package.steps
      end
      error = assert_raises(RPEFT::GenerationError) { writing('a', 'b').public_send(name, {}) { break } }
      assert_match(/cannot pass through Python; raise an exception to end a generation early/, error.message)
    end
  end

  def test_a_loaded_model_is_used_only_from_the_thread_and_process_python_started_in
    own_by(Thread.new { nil }.tap(&:join), Process.pid)
    backend = LoadedBackend.new({})

    %i(open_model generate_loaded close_model).each do |call|
      error = assert_raises(RPEFT::ConfigurationError) { backend.public_send(call, {'handle' => 1}) }
      assert_match(/from the thread and process that first used Python/, error.message)
    end

    # A forked child inherits the record and the Thread.
    own_by(Thread.current, Process.pid + 1)

    assert_raises(RPEFT::ConfigurationError) do
      backend.open_model({})
    end
    assert_empty backend.entered

    own_by(Thread.current, Process.pid)
    backend.open_model({})

    assert_equal [[:open_model, {}]], backend.entered
  end

  def test_a_thread_that_waited_while_another_started_python_never_enters_it
    [nil, RPEFT::DependencyError].each do |failure|
      own_by(nil)
      importing = Queue.new
      finish = Queue.new
      imports = []
      # A backend each, as replacing RPEFT.backend gives: the interpreter is still one.
      first, second = Array.new(2) {
        LoadedBackend.new({}).tap { |backend|
          package = backend.send(:import_backend)
          backend.define_singleton_method(:import_backend) do
            imports << Thread.current
            importing << true
            finish.pop
            # Only now, with the other thread already waiting, does anyone own the interpreter.
            RPEFT::Backend::Python.interpreter_owner
            raise failure if failure

            package
          end
        }
      }

      starting = Thread.new { open_or_error(first) }
      importing.pop
      waiting = Thread.new { open_or_error(second) }
      Thread.pass until waiting.stop?
      2.times do
        finish << true
      end

      assert_instance_of RPEFT::ConfigurationError, waiting.value
      assert_instance_of failure || Hash, starting.value
      assert_equal [starting], imports
      assert_empty second.entered
    end
  end

  def test_the_interpreters_owner_is_kept_when_the_import_fails_and_across_backends
    own_by(nil)
    owner = [Thread.current, Process.pid]
    2.times do
      pycall = Module.new
      pycall.const_set(:Error, Class.new(StandardError))
      pycall.const_set(:PyError, Class.new(pycall::Error))
      pycall.define_singleton_method(:import_module) do |_name|
        raise self::PyError, 'the import failed'
      end
      with_pycall(pycall) do
        assert_raises(RPEFT::DependencyError) { RPEFT::Backend::Python.new.send(:import_backend_module) }
      end

      assert_equal owner, RPEFT::Backend::Python.instance_variable_get(:@interpreter_owner)
    end

    refused = Thread.new { assert_raises(RPEFT::ConfigurationError) { LoadedBackend.new({}).open_model({}) } }
    refused.join
  end

  def test_the_exit_hook_leaves_pythons_handlers_to_the_process_that_started_python
    backend = RPEFT::Backend::Python.new
    hooks = []
    backend.define_singleton_method(:at_exit) do |&hook|
      hooks << hook
    end
    atexit = FakeAtexit.new
    backend.send(:install_exit_hook, atexit)

    Process.stub(:pid, Process.pid + 1) do
      hooks.each(&:call)
    end

    refute atexit.ran

    hooks.each(&:call)

    assert atexit.ran
  end

  def test_run_exit_handlers_runs_the_python_atexit_handlers
    atexit = FakeAtexit.new

    RPEFT::Backend::Python.run_exit_handlers(atexit)

    assert atexit.ran
  end

  def test_run_exit_handlers_ignores_a_failing_python_handler
    atexit = Object.new
    def atexit._run_exitfuncs
      raise 'handler failed'
    end

    assert_nil RPEFT::Backend::Python.run_exit_handlers(atexit)
  end

  def test_install_exit_hook_runs_the_python_atexit_handlers_at_exit
    backend = RPEFT::Backend::Python.new
    hooks = []
    backend.define_singleton_method(:at_exit) do |&hook|
      hooks << hook
    end
    atexit = FakeAtexit.new

    backend.send(:install_exit_hook, atexit)

    refute atexit.ran
    hooks.each(&:call)
    assert atexit.ran
  end

  private

  def writing(*pieces)
    package = WritingPackage.new(*pieces)
    RPEFT::Backend::Python.new.tap do |backend|
      backend.define_singleton_method(:import_backend) do
        package
      end
      backend.define_singleton_method(:package) { package }
    end
  end

  def open_or_error(backend)
    backend.open_model({})
  rescue RPEFT::Error => e
    e
  end

  def own_by(thread, pid = nil)
    RPEFT::Backend::Python.instance_variable_set(:@interpreter_owner, thread && [thread, pid])
  end

  def with_pycall(pycall)
    defined = Object.const_defined?(:PyCall)
    saved = Object.send(:remove_const, :PyCall) if defined
    Object.const_set(:PyCall, pycall)
    yield
  ensure
    Object.send(:remove_const, :PyCall)
    Object.const_set(:PyCall, saved) if defined
  end

  def with_env(pairs)
    saved = pairs.keys.to_h { |key| [key, ENV.fetch(key, nil)] }
    pairs.each do |key, value|
      ENV[key] = value
    end
    yield
  ensure
    saved.each { |key, value| ENV[key] = value }
  end

  def fake_venv_python(with_pyvenv_cfg:)
    venv = File.join(@workdir, 'venv')
    FileUtils.mkdir_p(File.join(venv, 'bin'))
    FileUtils.mkdir_p(File.join(venv, 'lib', 'python3.12', 'site-packages'))
    python = File.join(venv, 'bin', 'python')
    File.write(python, '')
    File.write(File.join(venv, 'pyvenv.cfg'), "home = /opt/python\n") if with_pyvenv_cfg
    python
  end

  def fake_dot_venv
    python = fake_venv_python(with_pyvenv_cfg: true)
    FileUtils.chmod(0o755, python)
    FileUtils.mv(File.join(@workdir, 'venv'), File.join(@workdir, '.venv'))
  end
end
