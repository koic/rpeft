# frozen_string_literal: true

module RPEFT
  class Error < StandardError; end

  # Python, PyCall, or a required Python package is missing or unusable.
  class DependencyError < Error; end

  # Invalid options were passed to the Ruby API.
  class ConfigurationError < Error; end

  # The dataset file is missing or not in the expected JSONL format.
  class DatasetError < Error; end

  # The base model or an adapter directory could not be loaded.
  class ModelLoadError < Error; end

  # LoRA training failed. The original Python error is available via #cause.
  class TrainingError < Error; end

  # Merging the adapter into the base model failed.
  class MergeError < Error; end

  # Text generation failed.
  class GenerationError < Error; end

  # Uploading to the Hugging Face Hub failed, or the Hub refused it.
  class HubError < Error; end

  # Exporting a model to another format, such as GGUF, failed in the external tool doing the conversion.
  class ExportError < Error; end

  # What Python raised, as text: the cause of an error from a LoadedModel. Holding no Python object, it keeps no model
  # or prompt in memory, and printing it from any thread never enters Python. Not an RPEFT::Error, as it is only a cause.
  class PythonError < StandardError
    # The name of the Python exception class, such as "ValueError", and the traceback as Python prints it.
    attr_reader :type, :traceback

    def initialize(type:, message:, traceback:)
      @type = type
      @traceback = traceback
      super("#{type}: #{message}")
    end
  end
end
