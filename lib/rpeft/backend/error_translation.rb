# frozen_string_literal: true

module RPEFT
  module Backend
    # Maps the "[stage:xxx]" token that the bundled Python backend prefixes to its error messages
    # onto the Ruby exception hierarchy.
    # Parsing arbitrary Python exception class names would be brittle across library versions;
    # parsing a sentinel we emit ourselves is deterministic.
    module ErrorTranslation
      STAGE_MAP = {
        'dependency' => DependencyError,
        'device' => DependencyError,
        'model_load' => ModelLoadError,
        'dataset' => DatasetError,
        'training' => TrainingError,
        'adapter_save' => TrainingError,
        'merge' => MergeError,
        'generation' => GenerationError,
        'hub' => HubError
      }.freeze

      def self.translate(error, default:)
        stage = error.message[/\[stage:(\w+)\]/, 1]
        error_class = STAGE_MAP.fetch(stage, default)
        error_class.new(error.message.sub(/\[stage:\w+\]\s*/, ''))
      end

      # The error for a failure the backend returned as data, and the cause to raise it with;
      # see python/rpeft_backend/_loaded.py.
      def self.from_data(data, default:)
        error_class = STAGE_MAP.fetch(data['stage'], default)
        [
          error_class.new(data['message'].to_s.sub(/\[stage:\w+\]\s*/, '')),
          PythonError.new(type: data['type'], message: data['detail'].to_s, traceback: data['traceback'].to_s)
        ]
      end
    end
  end
end
