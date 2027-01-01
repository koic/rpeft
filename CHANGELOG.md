# Changelog

## 0.22.0 (2027-01-02)

An adapter in use can now be traced to the base model, the runs, and, if asked for, the data it comes from. The file name of the dataset was always recorded until now, so give `provenance: true` where something reads it from the metadata.

### Added

- An adapter records the commit of its base model, the number of examples it was trained on, and the runs before it if it was trained further. With `provenance: true` (`rpeft lora train --provenance`) it also records the file names and SHA-256 digests of its datasets. `push_to_hub` leaves out what tells of the datasets, the runs before, and the scores unless `provenance: true` (`rpeft push --provenance`) is given
- `rpeft lora show` shows what an adapter was trained on, and with `--against` what differs from another, as `RPEFT::LoRA::Adapter#differences` does
- `evaluate` of an adapter takes `record: true` (`rpeft evaluate --record`) to add its scores to the metadata of the adapter

### Changed

- The file name of the dataset is no longer recorded in `rpeft_metadata.json` unless `provenance: true` is given, as the name goes wherever the adapter's directory does. That of an adapter trained before stays in its file

## 0.21.0 (2027-01-01)

Training with the defaults now gives another, larger adapter, which answered more questions rightly in all of 22 comparisons on two tasks with three models. Give `target_modules: nil` where the memory only just sufficed, or to go on with a run begun before.

### Changed

- `RPEFT::LoRA.train` and `search` (`rpeft lora train`, `rpeft lora search`) train every linear layer by default, rather than the few PEFT names for the architecture, which learned less in every comparison we made. An adapter is larger, 18 MB instead of 2 MB for a 0.5B model, and training takes more memory and time. `target_modules: nil` (`--target-modules peft-defaults`) gives the former default. A run begun before is resumed with it

### Fixed

- Resuming a run with other `target_modules:` than it began with is refused, with what to give instead. It failed with a message about the optimizer, or, for as many modules of other names, went on without the weights learned so far for those

## 0.20.0 (2026-12-31)

An adapter that is to replace another can now be compared with it question by question, since one with the same score may answer others wrongly.

### Added

- `compare` of an evaluation, of an adapter or of a model in Ollama, tells which questions are answered rightly now and were not in an earlier one, and the other way round. `save` keeps an evaluation for that
- `rpeft evaluate --against` compares with a file that `--output` wrote, and `--fail-if-worse` exits with 3 if the score fell

### Fixed

- A newline or a tab in the path given to `rpeft evaluate --output` is shown escaped rather than as it is

## 0.19.0 (2026-12-30)

What an application gets from Ollama can now be checked before it is put to use: how much of the quality of an adapter is left once it is shipped.

### Added

- `RPEFT::Ollama.evaluate` and `rpeft evaluate --ollama` score a model as Ollama runs it, merged and quantized, on the dataset its adapter is evaluated on

### Changed

- `push_to_hub` (`rpeft push`) leaves the file name of the dataset out of the `rpeft_metadata.json` it uploads, and refuses a directory that holds a `.jsonl` file, such as the answers of an evaluation. Move it out of the directory to push

### Fixed

- Training or merging into a directory that holds a link is refused, as it changed the file the link leads to
- The second and further lines of an error are indented, so that they do not read as lines of the report

## 0.18.1 (2026-12-29)

A model registered with Ollama no longer answers the same question differently from one time to the next. One registered before has to be registered again for that.

### Fixed

- A model registered with Ollama (`export_to_ollama`, `rpeft export ollama`) takes the most likely answer, as RPEFT does. It was left to Ollama's default, which samples.
  `replace: true` (`--replace`) registers a model again

## 0.18.0 (2026-12-28)

Fine-tuning can now be done from the command line at every step, from checking a dataset to shipping the model, as the search of the options has a command too.

### Added

- `rpeft lora search` searches the options of training as `RPEFT::LoRA.search` does

## 0.17.0 (2026-12-27)

A search can now find the options to train with, such as the learning rate, by trying several and keeping the best adapter.

### Added

- `RPEFT::LoRA.search` trains with every combination of the values given for some options and keeps the adapter with the lowest validation loss

### Changed

- `alpha:`, `dropout:`, and `learning_rate:` that are infinite or neither an Integer nor a Float raise `RPEFT::ConfigurationError`. They failed later, some once the model had loaded

## 0.16.0 (2026-12-26)

An adapter can now be trained further, on more examples, without starting over from its base model. A run of training can also be repeated from its seed.

### Added

- `RPEFT::LoRA::Adapter#train` (`rpeft lora train --adapter`) trains an adapter further, on more examples, and returns a new one
- `RPEFT::LoRA.train` accepts `seed:` (`--seed`), 42 by default. `eval_split:` holds out the same examples whatever it is

### Changed

- Training twice with the same dataset, options, library versions, and device gives the same adapter. LoRA's weights were drawn before anything was seeded,
  so every run started from others

## 0.15.0 (2026-12-25)

A check of a dataset now also finds likely mistakes before time goes into training: examples that are in the evaluation dataset as well,
that contradict each other, or that repeat.

### Added

- `RPEFT::LoRA.check_dataset` and `rpeft lora train --dry-run` warn of examples that repeat another, that answer the same prompt otherwise, and,
  with `eval_dataset:` (`--eval-dataset`), that are in the evaluation dataset as well

### Changed

- A base model saved quantized other than in 4-bit NF4 is refused before training with `RPEFT::TrainingError`, a merge onto a base model saved quantized
  with `RPEFT::MergeError`, as Transformers cannot save it, and GGUF export of a model saved by bitsandbytes with `RPEFT::ConfigurationError`

### Fixed

- Training on a base model saved in 4-bit NF4 prepares it and records it as `quantization: :nf4` does, so the adapter generates with its base in 4-bit again,
  and such a model loads on the device asked for rather than on a GPU Transformers picks

## 0.14.0 (2026-12-24)

An adapter can now be shared on the Hugging Face Hub and used by its id, without a download by hand.

### Added

- `RPEFT::LoRA.train` writes a model card (`README.md`) into the adapter in place of PEFT's template, with the settings it was trained with
  and how to load it, and without the dataset's file name, the device, or the losses
- `adapter.merge` writes a model card (`README.md`) that links the merged model to its base model on the Hugging Face Hub.
  `license:` (`--license` in the CLI) names its license
- Uploading an adapter or a merged model to the Hugging Face Hub (`push_to_hub`, `rpeft push`), privately unless `private: false` (`--public`) is given
- `RPEFT::LoRA::Adapter.load` takes the Hugging Face Hub id of an adapter, with `revision:` to pin a commit, and so does `--adapter` in the CLI.
  It takes the config, the safetensors weights, and RPEFT's metadata from the repository, and nothing else

### Changed

- Training with Transformers 5.23 or later uses its new name for gradient checkpointing, activation checkpointing, rather than the old one, which
  Transformers warns of and will remove. PEFT 0.22 does so too; an older one may still cause the warning. The option is still `gradient_checkpointing:`

## 0.13.0 (2026-12-23)

A model or an example length that ran out of memory while training may now fit, at the cost of some time.
Existing code trains as in 0.12.0. Merging into a base model that cannot be loaded without running its own code is now an error.

### Added

- `RPEFT::LoRA.train` accepts `gradient_accumulation_steps:` and `gradient_checkpointing:` (`--gradient-accumulation-steps` and `--[no-]gradient-checkpointing`),
  which train with less memory. With either, the evaluation after each epoch runs `batch_size:` examples at a time, 8 at most, and the metadata records it as `eval_batch_size`

### Fixed

- Merging no longer asks whether to run the code of a base model that cannot be loaded without it; such a model is refused, as it is everywhere else

## 0.12.0 (2026-12-22)

A model can now be talked to in the terminal, and its answers read while they are written.
It needs Transformers 5.6 or later. Existing code generates as in 0.11.1, and `rpeft generate` prints the same text, only sooner;
only an infinite `temperature:` and a `seed:` out of PyTorch's range raise another error, the seed before the model is loaded.

### Added

- `rpeft chat` holds a conversation with a model or an adapter, loaded once, and prints each reply as it is written
- `#generate` and `#chat` of a model, an adapter, and a `LoadedModel` accept a block, which is given the text piece by piece as it is written.
  Ctrl-C then ends a generation at the next token. `rpeft generate` prints its output as it is written

### Changed

- Transformers 5.6 or later is required, the oldest release PEFT goes on supporting, and `rpeft doctor` reports an older one as outdated.
  Upgrade it with `pip install --upgrade transformers`, or stay on 0.11.1, the last release that runs with Transformers 4
- A `temperature:` that is infinite raises `RPEFT::ConfigurationError` rather than `RPEFT::GenerationError`, and a `seed:` beyond what PyTorch takes raises it before the model is loaded rather than failing after it

## 0.11.1 (2026-12-21)

With Transformers 4, the oldest RPEFT supports, a model loaded in 4-bit trains with the current PEFT and generates with an adapter on a GPU or MPS.
Existing code trains and generates as in 0.11.0.

### Fixed

- With Transformers 4, an adapter on a base model loaded in 4-bit generates on the device asked for; PEFT moved the model to the GPU or MPS where there was one,
  so that it failed. Training turns the model's cache off, as Transformers 5 does, which BART for causal LM needs with Transformers 4
- Training on a model loaded in 4-bit works with PEFT 0.22 and Transformers 4; it failed with "element 0 of tensors does not require grad" unless
  the end-of-turn token's rows were trained

## 0.11.0 (2026-12-21)

Training can now stop where the adapter is at its best and keep it, without a validation dataset of your own, and no longer needs the names of a model's layers
where PEFT has no defaults for its architecture.
Existing code trains as in 0.10.0; only the label of the training loss that `rpeft lora train` prints and the class of two errors change.

### Added

- `RPEFT::LoRA.train` accepts `early_stopping_patience:`, which stops training after that many epochs without a lower validation loss
  and keeps the adapter of the best epoch instead of the last one
- `RPEFT::LoRA.train` accepts `eval_split:` (`--eval-split`), which holds a share of the dataset out of training and evaluates against it
- `rpeft lora train` accepts `--eval-dataset` and `--early-stopping-patience` and prints the validation loss. `--dry-run` checks the evaluation dataset too
- `RPEFT::LoRA.train` accepts `target_modules: 'all-linear'` (`--target-modules all-linear`), which adapts every linear layer but the output layer,
  so a model whose architecture PEFT has no defaults for can be trained without knowing the names of its layers. Without it, such a model is refused with a message saying so

### Changed

- A dataset file that cannot be read raises `RPEFT::DatasetError`, and a dataset check whose tokenizer cannot be loaded raises `RPEFT::ModelLoadError`

### Fixed

- `rpeft lora train` labels the training loss it prints as the average over the run, which it always was, rather than the final one
- `rpeft lora train` and `rpeft lora merge` show control characters in the name of the output directory instead of sending them to the terminal

## 0.10.0 (2026-12-20)

A model can now answer many questions for the cost of loading it once, and a dataset can be checked before a training run spends its time on it.
Existing code trains and generates as in 0.9.0.

### Added

- `RPEFT::Model#open` and `RPEFT::LoRA::Adapter#open` load a model once for many generations, where `#generate` and `#chat` load it for every call.
  They yield or return an `RPEFT::LoadedModel` with the same `#generate` and `#chat`, freed at the end of the block or by `#close`
- `RPEFT::LoRA.check_dataset` (`rpeft lora train --dry-run`) reads a dataset as training would, with the tokenizer alone,
  and lists the records that would stop training and those it would skip, with the lengths of the examples

### Fixed

- A forked child no longer runs the exit handlers of the Python its parent started
- Ctrl-C no longer leaves behind what a failure would remove: the temporary copy of a dataset, the temporary directory of an adapter being trained,
  and a partial merge or GGUF file, which made RPEFT refuse a retry to the same path

## 0.9.0 (2026-12-19)

Whether fine-tuning made a model better at its task can now be measured, by asking an adapter and its base model the same examples.
Existing code trains as in 0.8.0; generation stops earlier only where a model's generation config leaves out the EOS its tokenizer ends text with,
and warnings that logging captures keep the text Python gives them.

### Added

- `RPEFT::LoRA::Adapter#evaluate` answers the examples of an evaluation dataset with the adapter and with its base model, asked as in training,
  and scores both answers against the expected ones, by exact match or by `scorer:`. The result is an `RPEFT::Evaluation` with both scores and every answer
- `rpeft evaluate` does the same from the command line, printing both scores, and with `--output` writes every answer to a new JSONL file

### Changed

- A Python warning that `logging.captureWarnings` sends to logging reaches the application's filters and handlers with the text Python formats,
  control characters included, as RPEFT now shows them only in the warnings Python prints itself

### Fixed

- `#generate` also stops on the tokenizer's EOS, which text and instruction examples end with, where the model's generation config lists another token,
  so a model fine-tuned on them no longer runs past its answer until `max_new_tokens:`

## 0.8.0 (2026-12-16)

A merged model can now be put into Ollama with one command, given a llama.cpp checkout, without writing a Modelfile by hand.
Existing code trains and generates as in 0.7.0, except for how warnings are displayed and the size limit on an adapter's JSON files.

### Added

- `RPEFT::Model#export_to_ollama` (`rpeft export ollama`) exports a merged model to GGUF and registers it with Ollama,
  with a Modelfile that prompts it the way it was trained: text passed through, an instruction put under the headings it was trained with,
  or a chat shaped by the chat template and stopped where a turn ends. A model Ollama already has under the name is replaced only with `replace: true` (`--replace`).
  `rpeft doctor` reports the `ollama` it finds
- A merged model records the format of the dataset its adapter was trained on (`dataset_format` in `rpeft_metadata.json`)

### Changed

- `RPEFT::LoRA::Adapter.load` refuses a `rpeft_metadata.json` or `adapter_config.json` larger than 256 MB with `RPEFT::ModelLoadError`
  instead of reading it into memory

### Fixed

- Log messages of Transformers and PEFT, and Python warnings, show control characters, such as `\x1B`, as the CLI does, instead of printing them.
  They quote values of the model's files, which garbled the terminal. The colors and bold text of Transformers stay

## 0.7.0 (2026-12-11)

A model trained in 4-bit can now be compared with its base model, and run once merged, on the GPU it was trained on.
Code that passes no `quantization:` behaves as in 0.6.0, except that a malformed adapter directory no longer fails with a `TypeError`.

### Added

- `RPEFT::Model#generate` and `#chat` take `quantization: :nf4` (`--quantization nf4` in `rpeft generate`) to load the model in 4-bit,
  so a base model to compare against or a merged model runs where only its 4-bit form fits. An adapter still loads its base model as recorded

### Fixed

- An adapter directory whose `rpeft_metadata.json` or `adapter_config.json` is not of the shape RPEFT reads now raises `RPEFT::ModelLoadError`,
  or has those settings read as absent, instead of a `TypeError`. So does an unknown quantization recorded in the adapter metadata

## 0.6.0 (2026-12-08)

A model too large to fine-tune within a GPU's memory may now fit, such as a 7B model on a 16 GB GPU.
Code that passes no `quantization:` trains and generates as in 0.5.1.

### Added

- Training on a base model loaded in 4-bit NF4, as QLoRA does, with `quantization: :nf4` (`--quantization nf4` in the CLI),
  so a larger model fits in less memory. It needs the `bitsandbytes` package, which `rpeft doctor` now reports as optional.
  The adapter records the quantization (`training.quantization`), and generation with it loads the base model in 4-bit again

## 0.5.1 (2026-12-03)

Two more kinds of tokenizer now give a model that ends its replies: one without a chat template, and one set to append EOS.
Training with a tokenizer that has a chat template and appends no EOS, as in the README's example, gives the same adapter weights as in 0.5.0.

### Fixed

- Chat transcripts for a tokenizer without a chat template close each assistant reply with the tokenizer's EOS, when it has one,
  so a model fine-tuned on them can learn to end its replies instead of generating until `max_new_tokens:`.
  `#chat` and a merged model stop on that EOS even when the model's generation config leaves it out
- A tokenizer set to append EOS no longer doubles the EOS ending an example or ends a prompt with one; only the special tokens
  it puts in front, such as BOS, are added

## 0.5.0 (2026-11-28)

A base model fine-tuned on a chat dataset now ends its replies instead of running on until `max_new_tokens`.
Training on text or instruction data, or on a model that already stops at the end of a chat turn, such as an instruction-tuned one,
gives the same adapter weights as in 0.4.0.

### Added

- The adapter metadata records the format of the training dataset (`training.dataset_format`)

### Changed

- A base model trained on a chat dataset now learns to end its replies. When the chat template ends a turn with a token the model does not stop on,
  such as `<|im_end|>` for `Qwen/Qwen2.5-Coder-0.5B`, the adapter also trains that token's embedding (PEFT's `trainable_token_indices`),
  `#chat` stops on it, and merging adds it to the end-of-sequence tokens in `generation_config.json`. Before, such a model ran on past its answer until `max_new_tokens`

## 0.4.0 (2026-11-21)

A training run can now be followed from Ruby while it goes and compared with others afterwards. Code that passes no block behaves as in 0.3.0,
except that Ctrl-C now stops a run at the next logged step instead of after the last one.

### Added

- A block given to `RPEFT::LoRA.train` receives the progress of the run (`RPEFT::LoRA::Progress`) at every logged step and evaluation.
  An exception raised in the block ends the run
- The logged steps are recorded in the adapter metadata (`training.history`), with or without a block

### Changed

- Ctrl-C now ends a training run at the next logged step instead of after the last one

## 0.3.0 (2026-11-15)

A fine-tuned model can now leave RPEFT: exported to GGUF, it runs in Ollama, llama.cpp, and other local runtimes, with no Python where it is used.
Existing code behaves as it did in 0.2.0.

### Added

- GGUF export of a merged model (`RPEFT::Model#export_gguf`, `rpeft export gguf`) through llama.cpp's own tools,
  with Q8_0 by default and the K-quant types through `llama-quantize`. `chat_template: false` (`--no-chat-template`) leaves out
  the chat template for a model fine-tuned on plain text. `rpeft doctor` reports the llama.cpp tools it finds

## 0.2.0 (2026-11-10)

Upgrading changes what instruction and chat datasets train on, so the same data and options give a different adapter than in 0.1.0 (see the first entry).

### Changed

- Instruction and chat datasets now train on the answers alone: the prompt is read as context but no longer counts toward the loss.
  `train_on_prompt: true` (`--train-on-prompt` in the CLI) restores training on every token. Text datasets are unchanged
- An assistant turn opening a chat transcript, such as a greeting, answers nothing and is now read as context rather than trained on
- Examples whose answer does not fit within `max_length:` are skipped with a warning and counted in the adapter metadata (`skipped_examples` and `eval_skipped_examples`)

## 0.1.0 (2026-11-04)

The first release. It brings LoRA fine-tuning of large language models to Ruby, from training an adapter
to merging it into a standalone model and generating text, on Apple Silicon, CUDA, or CPU.

### Added

- LoRA fine-tuning from Ruby (`RPEFT::LoRA.train`) through PyCall, PyTorch, Hugging Face Transformers, and PEFT
- `RPEFT::LoRA::Adapter` and `RPEFT::Model` objects modeling the train, adapter, and merge lifecycle
- JSONL datasets in plain text (`text`), instruction (`instruction`/`input`/`output`), and chat (`messages`) formats,
  or the same records as an Enumerable of Hashes built in Ruby
- Evaluation during training (`eval_dataset:`), with the final `eval_loss` recorded in the adapter metadata
- Per-epoch checkpoints (`checkpoints:`) and resuming an interrupted run (`resume:`)
- Adapter merging (`adapter.merge`) into a standalone model with PEFT's `merge_and_unload`
- Text generation (`RPEFT::Model#generate`), greedy by default, with sampling options (`temperature:`, `top_p:`, `seed:`)
- Chat inference (`RPEFT::Model#chat`) with the model's own chat template
- Generation and chat with an adapter applied on top of its base model, without merging
  (`RPEFT::LoRA::Adapter#generate`, `RPEFT::LoRA::Adapter#chat`)
- Device auto-detection with CUDA > MPS > CPU priority (`RPEFT.device`)
- Environment diagnostics (`RPEFT.check`) that report missing and outdated Python packages
- `rpeft` CLI: `lora train`, `lora merge`, `generate`, `doctor`, and `version`
- Requires torch 2.6 or later and transformers 4.56 or later
