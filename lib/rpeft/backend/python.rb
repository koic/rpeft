# frozen_string_literal: true

require 'json'

module RPEFT
  module Backend
    # Default backend. Bridges to the bundled python/rpeft_backend package through PyCall.
    # Only JSON strings cross the PyCall boundary, so no Python object ever leaks into the Ruby API.
    #
    # PyCall and the Python interpreter are loaded lazily on the first call: `require "rpeft"`
    # must keep working without a Python environment.
    class Python
      PYTHON_DIR = File.expand_path('../../../python', __dir__)

      # The interpreter to use: the PYTHON environment variable when set, otherwise .venv/bin/python next to
      # the Gemfile of the running bundle, otherwise nil (PyCall falls back to python3 on PATH).
      # The bundle root rather than the current directory, so the choice does not depend on where a command
      # happens to be run.
      def self.default_python
        python = ENV.fetch('PYTHON', nil)
        return python if python && !python.empty?

        gemfile = ENV.fetch('BUNDLE_GEMFILE', nil)
        return nil if gemfile.nil? || gemfile.empty?

        bundle_venv = File.join(File.dirname(File.expand_path(gemfile)), '.venv', 'bin', 'python')

        File.executable?(bundle_venv) ? bundle_venv : nil
      end

      # When PYTHON points into a venv, returns its site-packages directory; nil otherwise.
      # Embedded CPython reports the Ruby binary as sys.executable, so the interpreter never detects
      # pyvenv.cfg on its own and the venv packages would be invisible without this.
      def self.venv_site_packages(python_path)
        return nil unless python_path

        venv_root = File.dirname(File.dirname(File.expand_path(python_path)))
        return nil unless File.file?(File.join(venv_root, 'pyvenv.cfg'))

        Dir[File.join(venv_root, 'lib', 'python*', 'site-packages')].first
      end

      # PyCall never finalizes the embedded interpreter, so without this Python's atexit handlers never run.
      # multiprocessing relies on them to unregister its semaphores (tqdm creates one for its progress bars),
      # and resource_tracker would otherwise warn about leaked semaphores when the process exits.
      def self.run_exit_handlers(atexit)
        atexit._run_exitfuncs
      rescue StandardError
        # The Ruby process is already exiting; a failing Python handler must not turn that into an error.
        nil
      end

      class << self
        # The thread and process that first enter Python, once per process: the interpreter belongs to the process,
        # so replacing RPEFT.backend does not change it. PyCall calls Python safely from that thread alone.
        # Set before the first PyCall call and kept when the import then fails, as Python is initialized all the same.
        def interpreter_owner
          @interpreter_owner ||= [Thread.current, Process.pid]
        end

        # Whether the current thread may use Python. A forked child inherits the record and the Thread, so the process
        # is compared too.
        def interpreter_owner?
          @interpreter_owner.nil? || @interpreter_owner == [Thread.current, Process.pid]
        end
      end

      # Shared by every backend, as they all start the same interpreter.
      IMPORT_LOCK = Mutex.new
      private_constant :IMPORT_LOCK

      # Yields each progress entry as a Hash. Whatever is raised while the block runs ends the run and is raised
      # from here once Python is back: PyCall drops an exception raised while Python is calling into Ruby,
      # and the training would carry on as if nothing had happened. That includes Interrupt, which Ruby raises
      # wherever its code happens to be running, so the rescue covers everything Python calls, not the block alone.
      #
      # detached: has failures carry text alone, and nothing of the run left in memory; see _loaded.returning_errors.
      def train_lora(config, detached: false, &on_progress)
        return call(:train_lora, config, default_error: TrainingError) unless on_progress

        call_back(
          detached ? :train_lora_detached : :train_lora, config, on_progress,
          default_error: TrainingError, block: 'the progress block', run: 'a run', through: detached ? :call_returning_errors : :call
        )
      end

      def evaluate(config, &on_example)
        call_back(:evaluate, config, on_example || proc {}, default_error: GenerationError, block: 'the block', run: 'an evaluation')
      end

      def merge_lora(config)
        call(:merge_lora, config, default_error: MergeError)
      end

      def generate(config, &on_text)
        return call(:generate, config, default_error: GenerationError) unless on_text

        call_back(:generate, config, text_to(on_text), default_error: GenerationError, block: 'the block', run: 'a generation')
      end

      def check_dataset(config)
        call(:check_dataset, config, default_error: DatasetError)
      end

      def download_adapter(config)
        call(:download_adapter, config, default_error: HubError)
      end

      def push_to_hub(config)
        call(:push_to_hub, config, default_error: HubError)
      end

      def detect_device(config = {})
        call(:detect_device, config, default_error: DependencyError)
      end

      def chat_format(config)
        call(:chat_format, config, default_error: ExportError)
      end

      def open_model(config)
        call_for_data(:open_model, config, default_error: ModelLoadError)
      end

      def generate_loaded(config, &on_text)
        return call_for_data(:generate_loaded, config, default_error: GenerationError) unless on_text

        call_back(:generate_loaded, config, text_to(on_text), default_error: GenerationError, block: 'the block', run: 'a generation', through: :call_for_data)
      end

      def close_model(config)
        call_for_data(:close_model, config, default_error: GenerationError)
      end

      def diagnostics
        call(:diagnostics, nil, default_error: DependencyError)
      end

      private

      # Python calls back at every step, so that a pending Interrupt is raised even while there is no text to give.
      def text_to(on_text)
        lambda do |entry|
          on_text.call(entry['text']) unless entry['text'].empty?
        end
      end

      # Calls name with a callback that hands each JSON entry Python passes to the block. What the block raises
      # stops the call and is raised from here: an exception crossing into Python is lost, so the callback answers
      # "stop" instead and the exception is raised once Python is back. through: is the method making the call.
      def call_back(name, config, on_entry, default_error:, block:, run:, through: :call)
        failure = nil
        callback = lambda do |json|
          next 'stop' if failure

          left_early = true
          on_entry.call(JSON.parse(json.to_s))
          left_early = false
          nil
        rescue Exception => e # rubocop:disable Lint/RescueException
          left_early = false
          failure = e
          'stop'
        ensure
          # break and throw leave the block without raising, and PyCall drops them as it drops exceptions,
          # so the run would go on to its end. They cannot be resumed once Python is back, so the run ends in an error;
          # next cancels the jump and hands Python the answer that stops the run.
          if left_early
            failure ||= default_error.new(
              "#{block} was left with break or throw, which cannot pass through Python; raise an exception to end #{run} early"
            )
            next 'stop'
          end
        end
        begin
          result = send(through, name, config, callback, default_error: default_error)
        rescue default_error
          raise unless failure
        end
        raise failure if failure

        result
      end

      def call(name, config, *extra, default_error:)
        facade = backend_module
        result = if config
          facade.public_send(name, JSON.generate(config), *extra)
        else
          facade.public_send(name)
        end

        JSON.parse(result.to_s)
      rescue Error
        raise
      rescue StandardError => e
        # Raising inside the rescue sets #cause to the original error,
        # so the Python traceback stays reachable for debugging.
        raise ErrorTranslation.translate(e, default: default_error)
      end

      # For the calls around a loaded model, which run only on the interpreter's thread and return their failures as
      # data, so no Python exception, and nothing it would keep in memory, reaches Ruby.
      def call_for_data(name, config, *extra, default_error:)
        # Checked once no other thread is starting Python, and before this one might: until then nobody owns it.
        backend_module do
          require_interpreter_owner
        end

        call_returning_errors(name, config, *extra, default_error: default_error)
      end

      # For what returns its failures as data, but can be called from any thread.
      def call_returning_errors(name, config, *extra, default_error:)
        result = call(name, config, *extra, default_error: default_error)
        return result unless result['error']

        error, cause = ErrorTranslation.from_data(result['error'], default: default_error)
        raise error, cause: cause
      end

      def require_interpreter_owner
        return if Python.interpreter_owner?

        raise ConfigurationError, 'a loaded model is used from the thread and process that first used Python through RPEFT; ' \
                                  'open one there, or in each forked worker before Python is used'
      end

      def backend_module
        IMPORT_LOCK.synchronize do
          yield if block_given?
          @backend_module ||= import_backend
        end
      end

      def import_backend
        # Both must be exported before the embedded Python imports torch/tokenizers,
        # so they are set here rather than in Python.
        ENV['TOKENIZERS_PARALLELISM'] ||= 'false'
        ENV['PYTORCH_ENABLE_MPS_FALLBACK'] ||= '1'
        python = self.class.default_python
        ENV['PYTHON'] = python if python

        configure_venv

        require_pycall

        import_backend_module
      end

      # PYTHONPATH is read at interpreter initialization, so this must run
      # before PyCall first touches Python.
      def configure_venv
        site_packages = self.class.venv_site_packages(ENV.fetch('PYTHON', nil))
        return unless site_packages

        entries = ENV['PYTHONPATH'].to_s.split(File::PATH_SEPARATOR)
        return if entries.include?(site_packages)

        ENV['PYTHONPATH'] = [site_packages, *entries].join(File::PATH_SEPARATOR)
      end

      def require_pycall
        require 'pycall'
      rescue LoadError
        raise DependencyError, 'PyCall is not installed. Add `gem "pycall"` to your Gemfile and run `bundle install`.'
      end

      # Referencing PyCall constants is only safe once require_pycall has succeeded,
      # hence the separate method.
      def import_backend_module
        # Before PyCall first enters Python.
        Python.interpreter_owner
        # Unconditional insert: this runs once per process (memoized in backend_module),
        # and checking membership via sys.path.to_a triggers PyCall list-conversion warnings.
        sys = PyCall.import_module('sys')
        sys.path.insert(0, PYTHON_DIR)

        backend = PyCall.import_module('rpeft_backend')
        install_exit_hook(PyCall.import_module('atexit'))
        backend
      rescue PyCall::PyError => e
        raise DependencyError, "failed to import the RPEFT Python backend: #{e.message}"
      rescue PyCall::Error => e
        raise DependencyError, "Python interpreter not found or PyCall failed to initialize (#{e.message}). " \
                               'PyCall needs a Python with a shared libpython built for the same CPU ' \
                               "architecture as Ruby; static builds (pyenv's default) and an x86_64 Ruby " \
                               'under Rosetta with an arm64 Python do not work. Set the PYTHON environment ' \
                               'variable to a compatible interpreter, e.g. PYTHON=$(command -v python3.12).'
      end

      # A forked child inherits this hook, but cleaning up the Python it inherited with it is its parent's to do.
      # On the parent's main thread the handlers run even where another thread started Python, though that is not safe
      # either: skipping them there leaves the process hanging in torch's own clean-up, which waits for Python's lock.
      def install_exit_hook(atexit)
        process = Process.pid
        at_exit { self.class.run_exit_handlers(atexit) if Process.pid == process }
      end
    end
  end
end
