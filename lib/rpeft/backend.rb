# frozen_string_literal: true

require_relative 'backend/error_translation'

module RPEFT
  # Seam between the Ruby API and the Python backend.
  #
  # A backend implements these methods, each taking and returning plain Hashes with String keys:
  #
  #   train_lora(config)    -> Hash, yielding a progress Hash per logged step when given a block;
  #                            what the block raises ends the run and is raised to the caller
  #   merge_lora(config)    -> Hash
  #   generate(config)      -> Hash, yielding the completion piece by piece when given a block;
  #                            what the block raises ends the generation and is raised to the caller
  #   evaluate(config)      -> Hash, yielding each example's answers as a Hash;
  #                            what the block raises ends the evaluation and is raised to the caller
  #   check_dataset(config) -> Hash
  #   push_to_hub(config)   -> Hash
  #   download_adapter(config) -> Hash, having written the adapter's files into output_dir
  #   detect_device(config) -> Hash
  #   chat_format(config)   -> Hash
  #   open_model(config)    -> Hash, with the handle generate_loaded and close_model take
  #   generate_loaded(config) -> Hash, yielding as generate does
  #   close_model(config)   -> Hash
  #   diagnostics           -> Hash
  #
  # Backend::Python is the default implementation. Tests inject a fake via RPEFT.backend=.
  module Backend
    def self.default
      require_relative 'backend/python'

      Python.new
    end
  end
end
