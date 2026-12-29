# frozen_string_literal: true

require 'fileutils'
require 'securerandom'
require 'tmpdir'

module RPEFT
  module LoRA
    # What LoRA.search found: every trial, the best of them, and its adapter.
    class Search
      # What a grid may hold. Other options change what the validation loss measures, such as max_length:, or may change
      # the size of the batches it is a mean over, such as batch_size:, so the losses of trials could not be compared.
      GRID_OPTIONS = %i(rank alpha dropout target_modules learning_rate epochs).freeze
      OPTIONS = [
        *GRID_OPTIONS, :batch_size, :max_length, :train_on_prompt, :quantization, :device, :early_stopping_patience, :gradient_accumulation_steps,
        :gradient_checkpointing, :seed, :provenance
      ].freeze

      # One run of training: the options the grid gave it, and its validation loss and metadata, or the error it ended with.
      Trial = Struct.new(:options, :eval_loss, :metadata, :error, keyword_init: true) do
        def failed?
          !error.nil?
        end
      end

      attr_reader :trials, :best, :adapter

      # @api private
      def initialize(model:, dataset:, eval_dataset:, output_dir:, grid:, options:, on_trial:)
        @model = model
        @dataset = dataset
        @eval_dataset = eval_dataset
        @output_dir = output_dir
        @grid = grid
        @options = options
        @on_trial = on_trial
        @trials = []
      end

      # @api private
      def run
        combinations = validated_combinations
        @destination = destination
        FileUtils.mkdir_p(File.dirname(@destination))

        # Beside the destination, so that an adapter gets there by renaming it, whole or not at all.
        @workspace = Dir.mktmpdir('.rpeft-search-', File.dirname(@destination))
        datasets = copied_datasets
        combinations.each_with_index do |combination, index|
          try(combination, index, *datasets)
        end
        raise @trials.last.error unless @best

        @adapter = Adapter.load_directory(@destination, nil)
        finished = self
      ensure
        FileUtils.rm_rf(@workspace) if @workspace && !@stranded
        # Nobody was given it.
        FileUtils.rm_rf(@destination) if @destination && @output_dir.nil? && !finished
      end

      private

      def validated_combinations
        LoRA.validate_search(@grid, @options, @eval_dataset)

        keys = @grid.keys
        first, *rest = @grid.values

        first.product(*rest).map { |values| keys.zip(values).to_h }.each { |combination| LoRA.validate_trial(@options.merge(combination)) }
      end

      def destination
        return File.join(Dir.tmpdir, "rpeft-adapter-#{SecureRandom.hex(8)}") unless @output_dir

        dir = Directory.canonical(@output_dir)
        refuse_place_of_the_base_model(dir)

        if dir == Directory.canonical(Dir.pwd)
          raise ConfigurationError, 'output_dir is the current directory, which a search would replace; give it a directory below it'
        end

        if File.symlink?(dir) || (File.exist?(dir) && !(File.directory?(dir) && Dir.empty?(dir)))
          raise ConfigurationError, "output_dir #{dir} is not empty: a search puts its best adapter in the place of the whole directory, so give it a new or an empty one"
        end

        dir
      end

      # Once there is a directory of the name of a Hub id, Transformers takes it for the model.
      def refuse_place_of_the_base_model(dir)
        return if File.directory?(@model)

        place = Directory.canonical(@model)
        return unless dir == place || Directory.inside?(dir, place)

        raise ConfigurationError, "output_dir #{dir} would be taken for the base model #{@model} once it exists; pick another path"
      end

      # Copies, so that every trial sees the same data, whatever becomes of the file or of the Enumerable meanwhile.
      def copied_datasets
        {'train' => @dataset, 'eval' => @eval_dataset}.map do |name, given|
          next unless given

          dir = File.join(@workspace, name)
          Dir.mkdir(dir)
          dataset = Dataset.coerce(given)

          begin
            dataset.copy_to(dir)
          ensure
            dataset.discard unless dataset.equal?(given)
          end
        end
      end

      def try(combination, index, dataset, eval_dataset)
        dir = File.join(@workspace, "trial-#{index}")

        trial = begin
          adapter = LoRA.run_trial(@model, dataset, eval_dataset, dir, @options.merge(combination))
          loss = adapter.metadata.dig('training', 'eval_loss')
          error = TrainingError.new('the validation loss was not finite') unless loss

          Trial.new(options: combination, eval_loss: loss, metadata: adapter.metadata, error: error)
        rescue TrainingError => e
          Trial.new(options: combination, error: e)
        end

        @trials << trial

        promote(trial, dir) if !trial.failed? && (@best.nil? || trial.eval_loss < @best.eval_loss)

        FileUtils.rm_rf(dir)

        @on_trial&.call(trial)
      end

      # An interrupt waits until either the former best or this one is at the destination, whole.
      def promote(trial, dir)
        Thread.handle_interrupt(Object => :never) do
          # Others may read the directory for temporary files.
          File.chmod(0o700, dir) unless @output_dir
          replace(dir)

          @best = trial
        end
      end

      def replace(dir)
        former = File.join(@workspace, 'former')
        replaced = File.directory?(@destination)

        File.rename(@destination, former) if replaced

        begin
          File.rename(dir, @destination)
        rescue SystemCallError
          put_back(former) if replaced
          raise
        end

        FileUtils.rm_rf(former)
      rescue SystemCallError => e
        raise Error, "the adapter could not be put at #{@destination}: #{e.message}"
      end

      def put_back(former)
        File.rename(former, @destination)
      rescue SystemCallError => e
        @stranded = true

        raise Error, "the adapter could not be put at #{@destination}: #{e.message}; the best one so far is at #{former}"
      end
    end
  end
end
