# RPEFT

[![Gem Version](https://badge.fury.io/rb/rpeft.svg)](https://badge.fury.io/rb/rpeft)
[![CI](https://github.com/koic/rpeft/actions/workflows/main.yml/badge.svg)](https://github.com/koic/rpeft/actions/workflows/main.yml)

RPEFT is a Ruby toolkit for fine-tuning large language models with LoRA: check a dataset, train an adapter, evaluate it, and ship it.
Each step is a Ruby method and a command, with no Python to write. PyTorch, Hugging Face Transformers, PEFT, Datasets, and Accelerate do the heavy lifting through PyCall.
It is an independent project, not affiliated with Hugging Face.

## Features

- LoRA fine-tuning from JSONL files or Ruby Enumerables, in plain text, instruction, and chat formats
- Early stopping at the epoch with the lowest validation loss, measured on a share of the dataset held out for it
- A search of the options that keeps the adapter with the lowest validation loss
- Training on a base model loaded in 4-bit (QLoRA), so a larger model fits in less memory
- Training an adapter further on more examples, such as one from the Hugging Face Hub
- The same adapter again from the same seed, so that options can be compared
- Merging an adapter into its base model to produce a standalone model
- Generation and chat with a merged model, a Hugging Face model id, or an adapter on top of its base model
- `rpeft chat`, a conversation with a model in the terminal
- Text streamed to a block as it is written, and a model kept loaded for many generations
- Evaluation of an adapter against its base model on examples it was not trained on, and of the model Ollama runs in the end
- A record of what an adapter was trained on and how it scored, and what differs between two adapters
- GGUF export of a merged model for llama.cpp, Ollama, and other local runtimes, and registration with Ollama in one step
- Uploading an adapter or a merged model to the [Hugging Face Hub](https://huggingface.co/models), privately by default, and loading an adapter by its id
- Apple Silicon (MPS) as a first-class target, with CUDA and CPU auto-detected
- Per-epoch checkpoints, and resuming
- Training progress through a block, and its history in the adapter metadata
- A CLI for training, merging, and generation, and `rpeft doctor` to check the Python environment

## Fine-tuning workflow

Fine-tuning often takes more than one run: train, see how well the adapter answers, and if it falls short, change something and train again. These are the steps RPEFT helps with:

```mermaid
flowchart LR
  check[Check the dataset] --> train[Train an adapter] --> evaluate[Evaluate it] -- good enough --> use[Use it] --> ship[Ship it]
  evaluate -. not yet .-> improve[Search the options<br>or train further] -.-> evaluate
```

The methods and commands for each step are:

| Step               | Ruby                                                                                                                                                                     | Command                              |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------ |
| Check the dataset  | [`RPEFT::LoRA.check_dataset`](#dataset)                                                                                                                                  | `rpeft lora train --dry-run`         |
| Train an adapter   | [`RPEFT::LoRA.train`](#usage)                                                                                                                                            | `rpeft lora train`                   |
| Evaluate it        | [`adapter.evaluate`](#evaluation), and [`RPEFT::Ollama.evaluate`](#evaluating-a-model-in-ollama) for the model shipped to Ollama                                         | `rpeft evaluate`                     |
| Search the options | [`RPEFT::LoRA.search`](#searching-the-options)                                                                                                                           | `rpeft lora search`                  |
| Train further      | [`adapter.train`](#training-an-adapter-further)                                                                                                                          | `rpeft lora train --adapter`         |
| Use it             | [`generate`, `chat`](#generation), and [`open`](#keeping-a-model-loaded)                                                                                                 | `rpeft generate`, `rpeft chat`       |
| Ship it            | [`adapter.merge`](#merging-an-adapter), [`push_to_hub`](#sharing-on-the-hugging-face-hub), [`export_gguf`](#exporting-to-gguf), [`export_to_ollama`](#running-in-ollama) | `rpeft lora merge`, `push`, `export` |

Where an adapter can be shipped, and whether to merge it first, is shown in [Shipping an adapter](#shipping-an-adapter).

## The model behind the API

[LoRA](https://arxiv.org/abs/2106.09685) keeps the base model weights $W_0$ frozen and learns a low-rank update of rank $r$, scaled by $\alpha / r$:

```math
\begin{aligned}
W &= W_0 + \Delta W \\
\Delta W &\approx \frac{\alpha}{r} BA
\end{aligned}
```

$A$ and $B$ are small matrices that together typically hold well under 1% of the model's parameters. Training produces them; merging adds $\frac{\alpha}{r} BA$ back into $W_0$.
The API is the same shape:

```mermaid
flowchart LR
  base[Base Model] -- train --> adapter[LoRA Adapter] -. merge .-> merged[Merged Model]
```

Merging is optional: an adapter can also generate on top of its base model as is.

The [`rank:` and `alpha:` options](#training-options) of `RPEFT::LoRA.train` are exactly the $r$ and $\alpha$ above.

## Requirements

- Ruby 3.0+
- Python 3.10+ with a shared libpython (static Python builds such as pyenv's default do not work; tested with Python 3.12)
- Ruby and Python built for the same CPU architecture. On Apple Silicon, an x86_64 Ruby running under Rosetta cannot load an arm64 libpython;
  a symbol error such as `_Py_NoneStruct` from `rpeft doctor` usually means this mismatch
- The Python packages `torch` (2.6 or later), `transformers` (5.6 or later), `peft`, `datasets`, and `accelerate`,
  and optionally `bitsandbytes` for [training in 4-bit](#training-in-4-bit)

## Installation

Add the gem to your Gemfile:

```console
$ bundle add rpeft
```

Set up a Python environment. With venv:

```console
$ python3 -m venv .venv
$ .venv/bin/pip install torch transformers peft datasets accelerate
```

Or with uv:

```console
$ uv venv
$ uv pip install torch transformers peft datasets accelerate
```

Note for pyenv users: PyCall needs a shared libpython, so install the interpreter with:

```console
$ PYTHON_CONFIGURE_OPTS="--enable-shared" pyenv install 3.12
```

When a `.venv` directory sits next to the Gemfile, RPEFT uses it automatically under `bundle exec` or `bundler/setup`. Set the `PYTHON` environment variable to override the interpreter,
then check the environment:

```console
$ bundle exec rpeft doctor
```

`rpeft doctor` reports the Python interpreter, each required package, and the available devices, and tells you what is missing or outdated.

## Usage

As a first run, teach a small model to answer questions about Ruby with a line of code. Get the sample dataset, 40 questions with their answers:

```console
$ curl -O https://raw.githubusercontent.com/koic/rpeft/master/examples/ruby_answers.jsonl
```

Each line is one example, as JSON (see [Dataset](#dataset) for this and the other formats):

```json
{"text":"User: How do I reverse an array?\nAssistant: [1, 2, 3].reverse\n# => [3, 2, 1]"}
```

Save this as `train.rb`:

```ruby
require 'rpeft'

adapter = RPEFT::LoRA.train(
  model: 'Qwen/Qwen2.5-Coder-0.5B',
  dataset: 'ruby_answers.jsonl',
  rank: 8, # The LoRA rank r
  alpha: 16,
  dropout: 0.05,
  epochs: 10 # Passes over the dataset
)
adapter.save('./ruby-lora')

model = adapter.merge # W = W0 + (alpha / r) B A
model.save('./ruby-model')

# Not among the 40 questions, and asked in the form the model was trained on.
prompt = "User: How do I find the minimum value in an array?\nAssistant:"
puts 'Before:', RPEFT::Model.new(path: 'Qwen/Qwen2.5-Coder-0.5B').generate(prompt)
puts 'After:', model.generate(prompt)
```

```console
$ bundle exec ruby train.rb
```

The first run downloads the model, about 1 GB. Training itself takes about 10 seconds on an M4 Max. Among the log of the Python libraries, the output is like this:

```text
Before:
 To find the minimum value in an array, you can use the following steps:

1. Initialize a variable to store the minimum value, let's call it `min_value`.
...
After:
 [3, 7, 2].min
# => 2
```

With these settings, training adds about 4.4 million parameters to the model's 494 million (0.9%), and leaves those as they are.

`RPEFT::LoRA.train` returns a `RPEFT::LoRA::Adapter` that knows its `path`, `base_model`, `rank`, `alpha`, `dropout`, `target_modules`, and training `metadata`.
`adapter.merge` returns a `RPEFT::Model` with `path` and `base_model`. `save` moves the artifact to the given path; a destination produced by a previous `save` is replaced,
so scripts can be re-run, while any other existing path is refused.

### Stopping at the best epoch

An epoch is one pass over the whole dataset. Too few leave the task unlearned, while after too many the adapter memorizes its examples and gets worse at any other.
Given examples to evaluate on and a patience, training stops by itself once the loss on them no longer falls:

```ruby
adapter = RPEFT::LoRA.train(
  model: 'Qwen/Qwen2.5-Coder-0.5B',
  dataset: 'train.jsonl',
  eval_split: 0.1, # A tenth of the examples, held out of training to evaluate on
  epochs: 15, # At most
  early_stopping_patience: 2 # Stop after 2 epochs in a row that bring no improvement
)
adapter.metadata['training'].values_at('best_epoch', 'completed_epochs', 'stopped_early') # => [10, 12, true]
```

The adapter is evaluated after every epoch on the examples held out. Their validation loss measures how far its answers are from the expected ones, so lower is better. For example:

| Epoch | Validation loss | Result                                                      |
| ----- | --------------- | ----------------------------------------------------------- |
| 9     | 0.8841          | Lower than before                                           |
| 10    | 0.8813          | The lowest                                                  |
| 11    | 0.8830          | No improvement                                              |
| 12    | 0.8852          | No improvement for the second time in a row: training stops |

The adapter returned is that of epoch 10, not of the last one. A patience of 2 or 3 is a good start, as a single worse epoch may be chance.

The lowest loss does not always mean the most right answers. Where a question has one right answer, such as a category or JSON, the answers can go on improving for epochs after the loss was at its lowest.
We trained `Qwen/Qwen2.5-Coder-0.5B` on 100 and 1,000 examples of two such tasks, with `target_modules: nil`. In 8 of 10 runs, the adapter after 12 epochs answered more of 300 test questions rightly than the one chosen with a patience of 2.
For such a task, start without a patience, with 10 epochs for about a hundred examples and the default of 3 for a thousand or more, then try more and compare the adapters with [`#evaluate`](#evaluation). With a thousand, 8 epochs got a few more answers right than 3.

- `eval_dataset:` takes a dataset of your own instead of `eval_split:`. Prefer it when the examples to evaluate on should be picked by hand or scored with [`#evaluate`](#evaluation) afterwards,
  or when near-duplicates, such as rephrased questions, must not end up on both sides
- Which examples `eval_split:` holds out is random, but the same for the same data and options. Resume a run with `resume: true` only with both unchanged, `max_length:` and `train_on_prompt:` included,
  or it may train on examples the first run held out
- Without `early_stopping_patience:`, the validation loss is only measured, and the adapter of the last epoch is kept. `adapter.metadata['training']` has both losses as `train_loss` and `eval_loss`:
  a validation loss far above the training loss is a sign of memorizing
- A patience of `epochs:` or more never stops early and only keeps the best epoch
- The best adapter so far is kept in memory, so `early_stopping_patience:` cannot be combined with `resume: true`
- With `early_stopping_patience:`, a validation loss that becomes NaN or infinite ends the run with `RPEFT::TrainingError`

### Progress

A block given to `RPEFT::LoRA.train` is called as the run goes, with a `RPEFT::LoRA::Progress` for every logged training step (every 5 updates of the weights)
and for the evaluation at the end of each epoch:

```ruby
adapter = RPEFT::LoRA.train(model: 'Qwen/Qwen2.5-Coder-0.5B', dataset: 'ruby_answers.jsonl') do |progress|
  puts "step #{progress.step}/#{progress.total_steps} loss #{progress.loss}"
end
```

A training step carries `loss` and `learning_rate`, an evaluation carries `eval_loss`, and both carry `step`, `total_steps`, and `epoch`; what a step lacks is `nil`.
An exception raised in the block ends the run, saves no adapter, and is raised from `train`. Ctrl-C ends a run the same way, at the next logged step.
`break` and `throw` cannot leave the block, which is called from Python: they end the run with `RPEFT::TrainingError`, so raise an exception to end it.
To stop early and keep an adapter, use [`early_stopping_patience:`](#stopping-at-the-best-epoch).

The same steps are kept with or without a block, so runs can be compared afterwards:

```ruby
adapter.metadata.dig('training', 'history')
# => [{"step" => 5, "epoch" => 0.5, "loss" => 1.81, "learning_rate" => 0.00019}, ...]
```

### Generation

`RPEFT::Model#generate` produces a completion for a prompt. It decodes greedily, or by beam search where the model's generation config asks for it,
so the output is deterministic for a given model and prompt.
The model can be a merged model directory or a Hugging Face model id, which makes a before and after comparison one call each:

```ruby
prompt = "User: How do I find the minimum value in an array?\nAssistant:"

base = RPEFT::Model.new(path: 'Qwen/Qwen2.5-Coder-0.5B')
base.generate(prompt, max_new_tokens: 64)  # A step-by-step explanation from the base model

model = adapter.merge
model.generate(prompt, max_new_tokens: 64) # Ruby code from the fine-tuned model
```

A model name is looked up as a local directory first, as Transformers does, so run RPEFT only in directories you trust.

Passing `temperature:` or `top_p:` switches decoding from greedy to sampling, which makes the model produce
different wording on each call. `seed:` makes sampled output reproducible again:

```ruby
model.generate(prompt, temperature: 0.7, top_p: 0.9, seed: 42)
```

`quantization: :nf4` loads the model in 4-bit, for one that fits only that way (see [Training in 4-bit](#training-in-4-bit)).

`RPEFT::LoRA::Adapter#generate` runs the same generation with the adapter applied on top of its base model, without merging.
Since an adapter is a few MB against roughly a gigabyte for a merged model, this is the cheap way to try an adapter,
including one received from someone else:

```ruby
adapter = RPEFT::LoRA::Adapter.load('./ruby-lora')
adapter.generate(prompt, max_new_tokens: 64) # the same output, no merged model needed
```

The base model is read from the metadata recorded in the adapter directory, so it does not have to be given again.
When the base model is a local directory, its absolute path is recorded there and in `adapter_config.json`,
since a relative path would point elsewhere once the adapter is loaded from another directory.
Check that path before sharing such an adapter; `Adapter.load` takes `base_model:` to load it against a model somewhere else.

`RPEFT::Model#chat` takes a transcript instead of a prompt and renders it with the model's own chat template, including the marker
that tells the model where its turn begins. Pass the whole transcript on every call to continue a conversation; roles are limited to `system`, `user`, and `assistant`:

```ruby
chat_model = RPEFT::Model.new(path: 'Qwen/Qwen2.5-Coder-0.5B-Instruct')

chat_model.chat([
  {role: 'user', content: 'How do I reverse an array in Ruby?'},
  {role: 'assistant', content: '[1, 2, 3].reverse'},
  {role: 'user', content: 'And the last element?'}
])
# => "The last element of the array is `3`."
```

`RPEFT::LoRA::Adapter#chat` does the same with the adapter applied on top of its base model.

Reach for `#chat` when the model understands a chat template: an instruction-tuned model, or one fine-tuned on chat-format data.
A base model is a different matter. `Qwen/Qwen2.5-Coder-0.5B`, for instance, ships a chat template but was never instruction-tuned,
so prompting it in chat form produces poor output while `#generate` with a plain prompt works well.
The rule behind this also applies to choosing a dataset format: the prompt at inference should look like the text the model was trained on.

### Streaming

Given a block, `#generate` and `#chat` pass it each piece of text as it is written, and still return the whole:

```ruby
model.generate(prompt, max_new_tokens: 256) { |text| print text }
```

The pieces joined are the completion. This works for a `Model`, a `LoRA::Adapter`, and a [`LoadedModel`](#keeping-a-model-loaded), and `rpeft generate` prints its output this way.
An exception raised in the block ends the generation and is raised from the call, and so does Ctrl-C, at the next token; without a block, Ctrl-C takes effect only once the generation is done.
Beam search and prompt lookup, when a model's generation config asks for them, and a few tokenizers settle on the text only at the end, so the block is then given all of it in one piece.

### Keeping a model loaded

`#generate` and `#chat` load the model for every call, which takes seconds to tens of seconds. To ask more than once, open the model:

```ruby
model.open do |loaded|
  puts loaded.generate(prompt, max_new_tokens: 64)
  puts loaded.chat([{role: 'user', content: 'How do I reverse an array in Ruby?'}])
end
```

`RPEFT::Model#open` and `RPEFT::LoRA::Adapter#open` load the model once, yield an `RPEFT::LoadedModel`, and free it when the block ends, however it ends.
`device:`, and `quantization:` for a `Model`, are given to `open`; the other options stay those of `#generate` and `#chat`.
Without a block, `open` returns the `LoadedModel`, to be freed with `#close`. Prefer the block: a model left open, by a forgotten `#close` or a Ctrl-C right as `open` returns,
holds its memory until the process exits. Each `open` loads a copy of its own.

A `LoadedModel` generates by the same code and options as `#generate` and `#chat`. A model that keeps state from one call to the next, such as a static cache,
or a generation config limited by time may still answer otherwise than a freshly loaded model, and such a cache stays in memory until the model is closed.

A `LoadedModel` refuses calls from any thread but the one that first used Python, and from a forked process.
See [Process model and limitations](#process-model-and-limitations).

### Evaluation

`RPEFT::LoRA::Adapter#evaluate` asks an adapter and its base model the same questions and scores both answers, which shows whether
fine-tuning made the model better at what it was trained for:

```ruby
adapter = RPEFT::LoRA::Adapter.load('./ruby-lora')
evaluation = adapter.evaluate('test.jsonl')
evaluation.baseline_score   # => 0.05
evaluation.fine_tuned_score # => 0.85
```

The evaluation dataset holds examples the adapter was not trained on, in the format it was trained on: instruction records, whose `output` is the answer expected,
or messages records ending with the assistant's reply, which is the answer expected to the messages before it, as the chat template renders it for training,
since some templates change a reply, such as by leaving out its reasoning. Each example is asked as training put it,
so no prompt is written by hand. Text records set no expected answer apart, so they are refused, as is a dataset in another format than the adapter recorded,
and a transcript that the chat template renders differently once its reply follows, which training refuses too unless it trains on the whole transcript.
Either way, the expected answer is the one generating it would give back: up to where generation stops, and decoded as an answer is.

By default an answer passes when it matches the expected one exactly, whitespace around it aside. That is strict: a base model rarely writes the training data's wording,
so its score is near zero on most datasets. `scorer:` says what a correct answer is for the task, returning `true` or `false`:

```ruby
adapter.evaluate('test.jsonl', scorer: ->(expected, actual) { actual.include?(expected) })
```

Any Ruby will do. For a model that answers in JSON, this passes the same data whatever its spacing and the order of its keys, and fails an answer that is not JSON:

```ruby
require 'json'

same_data = lambda do |expected, actual|
  JSON.parse(actual) == JSON.parse(expected)
rescue JSON::ParserError
  false
end

adapter.evaluate('test.jsonl', scorer: same_data)
```

[Comparing with an earlier evaluation](#comparing-with-an-earlier-evaluation) tells what an adapter got better and worse at than the one before it.

`evaluation.examples` holds each example's `expected` answer, its `prompt` as the model saw it, and the `fine_tuned` and `baseline` answers, each with `text`, `passed?`,
`new_tokens`, and `cut_off?`, which tells an answer that `max_new_tokens:` (256 by default) ended from one the model finished.
A block is called with each example as it is done; an exception raised in it, or Ctrl-C, ends the evaluation at the next example. `limit:` evaluates the first examples alone.

The base model answers from the model already loaded, with the adapter disabled through PEFT's `disable_adapter`, so evaluating needs no more memory than generating with the adapter.
Decoding is the one `#generate` uses, without sampling, which makes the scores repeatable on one machine. Each example takes two answers, and a base model often runs to `max_new_tokens:` on a prompt it was not trained for,
so the baseline is usually the slower half. An adapter trained in 4-bit is evaluated in 4-bit, base model included (`evaluation.quantization`); one made with plain PEFT records no such setting
and loads its base model unquantized. An adapter that changes the base model itself, by training biases, through an initialization such as PiSSA, by replicating layers, or by saving base weights such as resized embeddings,
is refused, since disabling it does not give the base model back.

### Comparing with an earlier evaluation

An adapter that is trained again answers some questions rightly that the one before it did not, and usually the other way round too, which the score alone does not show.
Keep the evaluation of the adapter in use, and compare that of the next one with it:

```ruby
adapter.evaluate('test.jsonl').save('support-v1.jsonl')

# After training the next one
comparison = next_adapter.evaluate('test.jsonl').compare('support-v1.jsonl')
comparison.fixed.size  # => 12
comparison.broken.size # => 4

comparison.broken.each do |change|
  puts change.example.prompt, change.before.text, change.after.text
end
```

`comparison.score` and `comparison.earlier_score` are the scores on the questions both evaluations hold, and `comparison.worse?` tells that the score fell. A fall by a few questions may be chance,
the more so the smaller the dataset.

Questions are matched by their prompt, so the dataset may grow or change its order in between; `comparison.added` and `comparison.removed` count those that only one evaluation holds.
The earlier answers are scored again, against the answers expected now and by the `scorer:` of the later evaluation, so correcting either does not look like a change of the adapter.

`save` writes the examples and answers to a new file that only its owner can read. As it repeats the dataset, keep it where the dataset may be kept.
Evaluations of [a model in Ollama](#evaluating-a-model-in-ollama) are compared the same way, such as those of two quantizations, but not with those of an adapter, whose questions are recorded in another form.

### Telling where an adapter comes from

An adapter records how it was trained, and with `provenance: true` (`--provenance`) also on which data, so that this can still be told when it has been in use for a year:

```ruby
adapter = RPEFT::LoRA.train(model: 'Qwen/Qwen2.5-Coder-0.5B', dataset: 'train.jsonl', output_dir: './support-v2', provenance: true)
```

```console
$ rpeft lora show --adapter support-v2
Base model:           Qwen/Qwen2.5-Coder-0.5B
Base model revision:  8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301
Rank:                 8
...
Dataset:              train.jsonl
Dataset SHA-256:      3f2a9c1b7d50...
Examples:             1000
...
Evaluated:            178/200 (89%) on test.jsonl, base model 1/200 (1%), exact match, SHA-256 9f86d081884c, 2026-12-30
```

The SHA-256 is that of the dataset's file, as `shasum -a 256 train.jsonl` prints it, so it tells whether a file is the one, even after it was edited under the same name. The revision is the commit of a base model from the Hugging Face Hub.
An adapter [trained further](#training-an-adapter-further) lists the runs before it as well, with their data only if `provenance: true` is given again.

The file names and digests are in the adapter's directory and go wherever it does, such as into a zip file or a Git repository. They may tell whose data it was, or that a file someone has was used, so nothing of them is recorded unless asked for.
What is not recorded cannot be added later: ask for it in every run of an adapter that is to be traced.

With `--against`, only what differs from an earlier adapter is shown:

```console
$ rpeft lora show --adapter support-v2 --against support-v1
Dataset SHA-256:  9bc1f0a2d4e6 -> 3f2a9c1b7d50
Examples:         800 -> 1000
Epochs:           3 -> 10
Eval loss:        0.4892 -> 0.3771
```

The scores are there only if an evaluation was asked to record them, since that changes the adapter's directory, and the file name and digest of its dataset only with `provenance: true` here as well:

```ruby
adapter.evaluate('test.jsonl', record: true, provenance: true)
adapter.metadata['evaluations'].last['passed'] # => 178

adapter.differences(RPEFT::LoRA::Adapter.load('support-v1'))
# => {"dataset_sha256" => ["9bc1f0a2...", "3f2a9c1b..."], "examples" => [800, 1000], "epochs" => [3, 10], "eval_loss" => [0.489154..., 0.377102...]}
```

Do not train into the directory of an adapter while it is evaluated with `record: true`. All of this is in `rpeft_metadata.json`, under the names `differences` uses.
What an adapter from plain PEFT or an earlier RPEFT does not record is shown as not recorded, and scores are recorded only for an adapter RPEFT trained.
A run resumed from a checkpoint with another dataset or base model than it began with does not record a digest or a revision that holds for only a part of it. Neither is a digest recorded of a file that changed during the run.

### Training options

| Option                         | Default        | Meaning                                                                                                |
| ------------------------------ | -------------- | ------------------------------------------------------------------------------------------------------ |
| `rank:`                        | `8`            | LoRA rank $r$, the rank of the low-rank update $BA$                                                    |
| `alpha:`                       | `16`           | LoRA scaling factor $\alpha$ (`lora_alpha` in PEFT)                                                    |
| `dropout:`                     | `0.05`         | LoRA dropout (`lora_dropout` in PEFT)                                                                  |
| `target_modules:`              | `'all-linear'` | Modules to adapt: every linear layer, names, or `nil` for the few that PEFT names for the architecture |
| `epochs:`                      | `3`            | Training epochs. About a hundred examples need [about 10](#stopping-at-the-best-epoch)                 |
| `batch_size:`                  | `4`            | Per-device batch size                                                                                  |
| `gradient_accumulation_steps:` | `1`            | Batches to accumulate before each update (see [Training with less memory](#training-with-less-memory)) |
| `gradient_checkpointing:`      | `nil`          | Recompute activations to save memory; `nil` keeps it as loaded, on for 4-bit                           |
| `learning_rate:`               | `2e-4`         | Learning rate                                                                                          |
| `seed:`                        | `42`           | Random seed of the run (see [Repeating a run](#repeating-a-run))                                       |
| `max_length:`                  | `512`          | Max token length per example                                                                           |
| `train_on_prompt:`             | `false`        | Compute the loss on prompts too, not only on answers (instruction and chat formats)                    |
| `quantization:`                | `nil`          | `:nf4` loads the base model in 4-bit (see [Training in 4-bit](#training-in-4-bit))                     |
| `eval_dataset:`                | `nil`          | Held-out dataset, in the same format as `dataset:`. Enables per-epoch evaluation                       |
| `eval_split:`                  | `nil`          | Hold this share of `dataset:` out for evaluation instead, such as `0.1`                                |
| `early_stopping_patience:`     | `nil`          | Stop after this many epochs without a lower validation loss, and keep the best epoch                   |
| `checkpoints:`                 | `false`        | Checkpoint every epoch so an interrupted run can resume; removed once training ends                    |
| `resume:`                      | `false`        | Resume from the last checkpoint in `output_dir`, given explicitly, with the same options               |
| `provenance:`                  | `false`        | Record the [file names and digests of the datasets](#telling-where-an-adapter-comes-from)              |
| `output_dir:`                  | `nil`          | Adapter output directory: new, empty, or an earlier output. `nil` uses a temporary one                 |
| `device:`                      | `:auto`        | `:auto`, `:cuda`, `:mps`, or `:cpu`                                                                    |

`target_modules:` chooses where in the model LoRA is applied. Modules are the named parts a model is built of, such as `q_proj` and `v_proj`, the query and value projections
of its attention layers; LoRA adds its trainable weights to the targeted ones and leaves the rest as they are. The name and its values are those of PEFT's `LoraConfig`.

- `'all-linear'`, the default, targets every linear layer but the output layer.
- `nil` takes the modules PEFT has for the model's architecture, usually the two above. The adapter is then a fraction of the size, 2 MB instead of 18 MB for `Qwen/Qwen2.5-Coder-0.5B`, and training takes less memory and time, at the price of what it learns.
  It was the default before RPEFT 0.21. For an architecture PEFT has no such modules for, such as Granite or OLMo 2, it raises an error.
- An Array names the modules, such as `%w(q_proj v_proj)`, for a choice of your own.

We trained both on two tasks, sorting bank messages into 77 kinds and turning requests into JSON, and asked 300 questions of each that the training had not seen. Every pair of runs went the same way:

| Model, examples, epochs                        | Bank messages, `nil` | `'all-linear'` | Requests, `nil` | `'all-linear'` |
| ---------------------------------------------- | -------------------- | -------------- | --------------- | -------------- |
| `Qwen/Qwen2.5-Coder-0.5B`, 1,000, 3            | 47%                  | 80%            | 35%             | 58%            |
| `Qwen/Qwen2.5-Coder-0.5B`, 100, 10             | 12%                  | 36%            | 13%             | 27%            |
| `HuggingFaceTB/SmolLM2-135M`, 1,000, 3         | 11%                  | 57%            | 10%             | 33%            |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, 1,000, 3 | 55%                  | 82%            | 40%             | 55%            |

A mixture of experts, such as Mixtral, and an architecture such as Mamba need the names of some layers, as neither of the two can tell which to train; the error says so.

### Training an adapter further

`adapter.train` goes on from an adapter with more examples, without starting over from the base model. It is for when the examples the adapter was trained on
are not at hand, as with one from the Hugging Face Hub, or are too many to train on again. With all of them at hand, training anew on everything together may do better.
It returns a new adapter and leaves the first as it is:

```ruby
adapter = RPEFT::LoRA::Adapter.load('./ruby-lora') # or its Hugging Face Hub id
better = adapter.train(dataset: 'more.jsonl', epochs: 1, output_dir: './ruby-lora-2')
```

```console
$ rpeft lora train --adapter ./ruby-lora --dataset more.jsonl --epochs 1 --output ./ruby-lora-2
```

- Trained on the new examples alone, an adapter can lose some of what the earlier ones taught, so mix some of those in. An [evaluation](#evaluation) of both adapters on
  the same examples shows whether it did.
- `rank:`, `alpha:`, `dropout:`, `target_modules:`, and `quantization:` are the adapter's and cannot be given, so one trained on fewer layers, as by default before RPEFT 0.21, goes on with those. The other options are those of `RPEFT::LoRA.train`,
  with their defaults rather than the values of the earlier run. The learning rate starts anew, so a lower one than at first may do.
- An adapter trained on chat messages goes on with messages, and one trained on text or instructions with either of those.
- The adapter may come from plain PEFT, if it is LoRA of the kind RPEFT trains; one with DoRA, rsLoRA, trained biases, or `modules_to_save`, for example, is refused.
- `resume: true` is something else: it takes up a run that was interrupted, from its checkpoints.

### Repeating a run

To tell whether an option made the difference or chance did, compare runs with the same `seed:` (`--seed`). It gives the same adapter for the same dataset, options,
library versions, and device: it sets the weights LoRA starts from, the order of the examples, and dropout.
So two values of an option, such as `learning_rate:`, can be compared from the same start, and runs that differ in `seed:` alone show how much is chance.
It is 42 unless given. Another device or library version gives other numbers, and some operations on a GPU are not exactly repeatable.

`eval_split:` holds out the same examples whatever the seed, so the validation losses of such runs can be compared. A run resumed from a checkpoint takes the same `seed:`
as the one interrupted, and another is refused.

### Searching the options

`RPEFT::LoRA.search` trains once for every combination of the values in `grid:` and keeps the adapter with the lowest validation loss.
Try [stopping at the best epoch](#stopping-at-the-best-epoch) first, which takes a single run, and search when the answers still fall short:

```ruby
search = RPEFT::LoRA.search(
  model: 'Qwen/Qwen2.5-Coder-0.5B', dataset: 'train.jsonl', eval_split: 0.1,
  grid: {learning_rate: [1e-4, 2e-4, 5e-4, 1e-3]},
  epochs: 10, early_stopping_patience: 2, output_dir: './best-lora'
) { |trial|
  puts "#{trial.options} #{trial.eval_loss}"
}

search.best.options # => {learning_rate: 0.001}
search.adapter      # => the adapter at ./best-lora
```

That is four runs of training, and every further option multiplies them. Begin with `learning_rate:`: on the small datasets we tried, it made the difference where there was one,
and `rank:` hardly any. Every trial starts from the same `seed:` and is measured on the same held-out examples, so the trials differ by their options alone.

- `grid:` takes `rank:`, `alpha:`, `dropout:`, `target_modules:`, `learning_rate:`, and `epochs:`. The other options are those of `RPEFT::LoRA.train`, the same for every trial. Options such as `max_length:` or `batch_size:`, which can change what the loss
  is measured on, cannot be searched, as the losses could not be compared.
- `search.trials` holds every trial with its `options`, `eval_loss`, and `metadata`. One that fails, by running out of memory for example, has an `error` instead, and the search goes on.
- `output_dir:` must be new or empty. Whenever a trial is the best so far, its adapter replaces the whole directory, so Ctrl-C leaves the best one found, and nothing else put there is kept. Use the adapter once the search is over.
- A search may find nothing better than a single run does, when the options already suit the dataset.
- The lowest loss is a little too good, as it was picked for being the lowest: measure the winner on examples of its own, with [`#evaluate`](#evaluation) for instance. A small lead may be chance, which another `seed:` shows.

`rpeft lora search` does the same from the [command line](#cli), for the options that are numbers.

To pick by a `scorer:` instead, write the loop yourself: train with each value, `#evaluate` each adapter on the same examples, and keep the one with the highest `fine_tuned_score`.

### Training with less memory

Memory runs short first while training, not while generating. Try these in order, each on top of the last:

- `batch_size: 1, gradient_accumulation_steps: 4` trains on one example at a time and updates the weights once every 4, so an update still learns from 4 examples
- `gradient_checkpointing: true` recomputes, in the backward pass, what the forward pass would otherwise keep, trading time for memory
- a shorter `max_length:`, since memory grows with the length of the longest example in a batch
- `target_modules: nil`, which trains [fewer layers](#training-options), and learns less for it
- [`quantization: :nf4`](#training-in-4-bit), which also turns checkpointing on by itself

`gradient_checkpointing:` left at `nil` keeps checkpointing as it is: on for a model loaded in 4-bit, and as the model's config has it otherwise, which is off but for a few models. `false` turns it off in either case.

```ruby
adapter = RPEFT::LoRA.train(
  model: 'Qwen/Qwen2.5-Coder-0.5B', dataset: 'train.jsonl', batch_size: 1, gradient_accumulation_steps: 4, gradient_checkpointing: true
)
```

The memory training took on top of the model, and the time it took for one epoch of 160 examples, for `Qwen/Qwen2.5-Coder-0.5B`
with examples of 512 tokens, on an M4 Max, where RPEFT trains in float32:

| `batch_size:` x `gradient_accumulation_steps:` | `gradient_checkpointing:` | Memory  | Time  |
| ---------------------------------------------- | ------------------------- | ------- | ----- |
| 4 x 1, the defaults                            | off, the default          | 17.0 GB | 39 s  |
| 1 x 4                                          | off                       | 5.8 GB  | 43 s  |
| 4 x 1                                          | `true`                    | 6.1 GB  | 53 s  |
| 1 x 4                                          | `true`                    | 2.4 GB  | 50 s  |

With `target_modules: nil`, the first took 13.7 GB and 25 s, and the last 2.3 GB and 37 s. The memory is what PyTorch held, which includes some it keeps to use again.
Checkpointing took up to a third more time here, for the recomputation, and accumulating little, though a GPU that gains from larger batches may slow down.
Both depend on the model, the example length, and the device, so time some tens of updates of your own before a long run: the first few mostly measure the start.

With either option, the evaluation after each epoch also runs `batch_size:` examples at a time, 8 at most, where it otherwise runs 8. That lowers the memory it takes as well,
but the validation loss is a mean over batches, so it compares only with one measured at the same `eval_batch_size`, which the adapter's metadata records.

Accumulation runs as Transformers runs it, and an update comes close to that of one larger batch, but not quite: dropout draws other numbers,
a batch padded on the left trains on the first token of each shorter example, predicted from the padding, and a term a model adds to its loss itself, such as Bamba's z-loss,
counts once per batch accumulated. A step, as `RPEFT::LoRA::Progress` counts it, is an update, so it takes `batch_size:` x `gradient_accumulation_steps:` examples.

### Training in 4-bit

`quantization: :nf4` loads the base model in 4-bit NF4 through bitsandbytes and trains LoRA on top of it, as QLoRA does, so a larger model fits in less memory.
On an NVIDIA T4, with 15 GB of GPU memory to use, `Qwen/Qwen2.5-Coder-7B` trained on the example dataset with `target_modules: nil` and answered through its adapter with at most 13 GB of GPU memory.
It needs the `bitsandbytes` package (`pip install bitsandbytes`), which loads in 4-bit on CUDA, and in version 0.50 on MPS and CPU as well:

```ruby
adapter = RPEFT::LoRA.train(model: 'Qwen/Qwen2.5-Coder-7B', dataset: 'ruby_answers.jsonl', quantization: :nf4, target_modules: nil)
```

The adapter records the quantization, and `#generate` and `#chat` on it load the base model in 4-bit again.
Merging adds the update to the base weights in their own precision, not to their 4-bit form. It needs system memory for the whole unquantized model, about 15 GB for a 7B model,
and the merged model may answer a little differently from the adapter, which was trained against the quantized weights.

A model that fits only in 4-bit, such as the base model to compare against or the merged model, generates in 4-bit with the same option:

```ruby
RPEFT::Model.new(path: 'Qwen/Qwen2.5-Coder-7B').generate(prompt, quantization: :nf4)
```

The model on disk stays as it is; only its copy in memory is quantized, and it may answer a little differently than in its own precision.

A base model saved in 4-bit NF4, as some are shared, loads in 4-bit whatever the options, so training on it takes it as `quantization: :nf4` and records it so.
A base model saved quantized any other way, such as in FP4 or 8-bit, is refused before training. Transformers cannot save a model loaded from a 4-bit checkpoint,
so a merge onto one is refused too: merge onto the same model in full precision, given as `base_model:` to `Adapter.load` (`--model` in the CLI).

### Dataset

Each line of a JSONL dataset is a JSON object in one of three shapes. The simplest has a `text` key:

```json
{"text":"User: How do I reverse an array?\nAssistant: [1, 2, 3].reverse\n# => [3, 2, 1]"}
{"text":"User: How do I get the length of a string?\nAssistant: 'hello'.length\n# => 5"}
```

Lines with `instruction`/`output` keys (and an optional `input`) are also accepted and rendered into a text prompt automatically:

```json
{"instruction":"Explain what Array#map does","output":"It returns a new array with the block applied to each element."}
```

The prompt is the instruction under a `### Instruction:` heading, the input, if any, under `### Input:`, and a `### Response:` heading that the output follows.
A model trained this way expects the same prompt at inference, up to and including the line break after `### Response:`:

```ruby
adapter.generate("### Instruction:\nExplain what Array#map does\n\n### Response:\n")
```

Chat transcripts are accepted as a `messages` array. These are rendered with the tokenizer's own chat template,
so the conversation is formatted the way the model expects. Roles are limited to `system`, `user`, and `assistant`,
the ones every chat template understands:

```json
{"messages":[{"role":"user","content":"How do I reverse an array?"},{"role":"assistant","content":"[1, 2, 3].reverse"}]}
```

For an instruction-tuned model, give instruction records as `messages` instead, the instruction and any input as the user's turn and the output as the assistant's:
the chat template then shapes the prompt in training, in `#chat`, and in any tool that reads the template, such as Ollama after a GGUF export.
A base model may not stop on the token its chat template ends a turn with: `Qwen/Qwen2.5-Coder-0.5B` stops on `<|endoftext|>` alone and never produced `<|im_end|>`,
and LoRA fine-tuning alone did not change that.
Trained on `messages`, such a model also learns that token's embedding, through PEFT's `trainable_token_indices`, so that it ends its replies:
`#chat` stops on the token, and a merged model lists it among the end-of-sequence tokens in its `generation_config.json`, as instruction-tuned models do.
When `target_modules:` gives the embeddings to LoRA, which PEFT does not combine with `trainable_token_indices`, they are left to LoRA instead.
To generate with the adapter outside RPEFT, such as through PEFT's `PeftModel`, pass the token in `eos_token_id` too.

In instruction and chat data, the prompt is read as context, but the loss is computed on the answers alone: the `output`, or every assistant turn after the first message with its end-of-turn marker.
A `text` line has no such boundary, so it is trained on as a whole. Pass `train_on_prompt: true` to compute the loss on every token instead.
Examples whose answer does not fit within `max_length:` are skipped with a warning, and the number skipped is recorded in the adapter metadata.

`RPEFT::LoRA.check_dataset` reads a dataset as `train` would, with the base model's tokenizer alone, so a problem shows in seconds rather than after the model loads:

```ruby
report = RPEFT::LoRA.check_dataset(model: 'Qwen/Qwen2.5-Coder-0.5B', dataset: 'train.jsonl', max_length: 512)
report.ok?                     # => false
report.errors.first.location   # => "line 12"
report.errors.first.message    # => "has a message whose role is not system, user, or assistant"
report.skipped_count           # => 5, the examples whose answer max_length cuts away
report.tokens                  # => {min: 42, median: 180, max: 1840}, the lengths before max_length cuts them
```

Unlike training, it does not stop at the first record that would stop training, but lists every one, by line, or by record number for Ruby records and `Dataset` objects;
each list holds the first 20, and `error_count` and `skipped_count` count them all. `ok?` means the dataset passes the preprocessing training runs on it:
the model, its memory, and the device are not checked, and the tokenizer's chat template runs as it does in training.

It also warns of records that training takes, but that are likely a mistake. With `eval_dataset:`, that includes those the evaluation dataset holds as well,
which make a validation loss or a score look better than it is:

```ruby
report = RPEFT::LoRA.check_dataset(model: 'Qwen/Qwen2.5-Coder-0.5B', dataset: 'train.jsonl', eval_dataset: 'test.jsonl')
report.warnings.each { |warning| puts "#{warning.location} #{warning.message}" }
# line 93 has the prompt of line 5 of the evaluation dataset
# line 87 has the same prompt as line 60 and another answer
# line 42 is the same example as line 18
```

Remove an example that is in both from the training dataset, not from the evaluation dataset: a score is comparable with earlier ones only while the evaluation dataset stays the same.

Examples are compared exactly, as the tokens training is given, so rephrased questions are not found, and what is found is true: whether it is a mistake is for you to say, as a prompt may well have several right answers.
Warnings leave `ok?` as it is, each kind lists the first 20, and `warning_counts` counts them all, as in `{'leak' => 1, 'conflict' => 1, 'duplicate' => 1}`. Text records are not compared with instruction records, whose form they do not share.

`dataset:` also accepts any Enumerable of record Hashes in the same three shapes, so data built in Ruby needs no file of its own:

```ruby
RPEFT::LoRA.train(
  model: 'Qwen/Qwen2.5-Coder-0.5B',
  dataset: CodingExample.where(language: 'Ruby').map { |example|
    {instruction: example.prompt, output: example.completion}
  }
)
```

A useful fine-tuning dataset teaches the model something it does not already do. The `examples/ruby_answers.jsonl` dataset in the repository teaches the model to answer programming questions with Ruby code only:
the base model replies with an explanation, often followed by Python code, while the fine-tuned model replies with a bare snippet and a `# =>` comment. The effect is visible at a glance in any spoken language,
because the difference is the shape of the output rather than its wording.

### Devices and Apple Silicon

The device is auto-detected with CUDA > MPS > CPU priority:

```ruby
RPEFT.device # => :mps
```

Apple Silicon Macs (M1 and later) are a first-class target: small models such as `Qwen/Qwen2.5-Coder-0.5B` fine-tune on MPS.
Training uses float32 on MPS (half precision there is numerically fragile), bfloat16 on capable CUDA GPUs, and `PYTORCH_ENABLE_MPS_FALLBACK=1` is set automatically for
operators MPS does not implement. Merging always runs on CPU, which is the memory-safest place for it.

### Shipping an adapter

Where an adapter goes decides whether to merge it into its base model first. RPEFT's exports to [GGUF](#exporting-to-gguf) and [Ollama](#running-in-ollama) need a merged model,
and so does a program that does not load adapters. The [Hugging Face Hub](#sharing-on-the-hugging-face-hub) takes either:

```mermaid
flowchart LR
  adapter[LoRA adapter] -- as it is --> code[Ruby with RPEFT<br>Python with PEFT]
  adapter -- push_to_hub --> hub[Hugging Face Hub]
  adapter -- merge --> model[Merged model]
  model -- push_to_hub --> hub
  model -- export_to_ollama --> ollama[Ollama]
  model -- export_gguf --> gguf[GGUF for llama.cpp<br>and other runtimes]
```

### Merging an adapter

An adapter works without merging: `#generate`, `#chat`, and `#evaluate` apply it on top of its base model, and it is small to keep or share: 18 MB for a model of 1 GB, or 2 MB with [`target_modules: nil`](#training-options).
Merge it when a model of its own is needed:

```ruby
model = RPEFT::LoRA::Adapter.load('./ruby-lora').merge(output_dir: './ruby-model')
model.generate(prompt)
```

Without `output_dir:`, the model is in a temporary directory until it is saved with `#save`. `rpeft lora merge` does the same from the [command line](#cli).

The merged model is as large as its base model, and the adapter stays as it is. Merging runs on the CPU and needs system memory for the whole base model.
An adapter trained in 4-bit may answer a little differently once merged; see [Training in 4-bit](#training-in-4-bit).

### Exporting to GGUF

A merged model can be written to a single GGUF file for llama.cpp, Ollama, and other local runtimes.
The conversion is done by llama.cpp's own `convert_hf_to_gguf.py`, which is not published as a package, so RPEFT needs a llama.cpp checkout:

```console
$ git clone https://github.com/ggml-org/llama.cpp ~/src/llama.cpp
$ .venv/bin/pip install sentencepiece # or, with uv: uv pip install sentencepiece
```

```ruby
model = adapter.merge(output_dir: './ruby-model')
model.export_gguf('./ruby-model.gguf', llama_cpp: '~/src/llama.cpp') # => "/path/to/ruby-model.gguf"
```

`llama_cpp:` defaults to the `LLAMA_CPP_DIR` environment variable. The converter runs in its own process with the Python RPEFT uses,
so the packages it needs beyond RPEFT's own go into the same environment. `sentencepiece` is one of them even for models without
a SentencePiece tokenizer, such as Qwen2.5, because the converter imports it before looking for one.

`quantize:` picks the type of the weights. `:q8_0` (the default), `:f16`, and `:bf16` are written by the converter directly.
`:q6_k`, `:q5_k_m`, and `:q4_k_m` are smaller and also need `llama-quantize`, found on `PATH` (`brew install llama.cpp`), in the checkout's `build/bin`,
or given as `llama_quantize:`. Small models lose more to quantization, which is why the default stays at 8 bits.

Export a model you merged yourself, from a directory no one else writes to while the export runs; an adapter is merged first.
An existing output file is never overwritten, and a failed export leaves nothing behind.

A GGUF file carries the model's chat template, and Ollama (checked with 0.33.1) wraps every prompt in it, even when a Modelfile gives a `TEMPLATE` of its own.
A model fine-tuned on plain text, like the example above, expects the prompt as it was in training, so export it without the chat template:

```ruby
model.export_gguf('./ruby-model.gguf', chat_template: false, llama_cpp: '~/src/llama.cpp')
```

This removes the default chat template, the one Ollama used in that check, and the list of named ones; templates stored under their own names, such as one for tool use, stay.
Leaving it out uses `gguf_new_metadata.py` from the same checkout and briefly needs room for one more copy of the file.
Keep the chat template for a model fine-tuned on chat-format data. [Running in Ollama](#running-in-ollama) makes either choice, and writes the Modelfile that goes with it.

The converter loads some tokenizers with `trust_remote_code=True`, so it runs offline with empty Hugging Face caches of its own, and a model directory is refused when it holds Python code,
`auto_map` in a JSON file, a link leading out of it or to a directory, a hard link, or a special file. Any of these could run code or carry another file, such as a credential, into the GGUF file.
The checks run before the converter starts, which is why the directory must not change during the export.

### Running in Ollama

`export_to_ollama` registers a merged model with [Ollama](https://ollama.com), set up to be prompted the way it was trained.
It exports the model to GGUF on the way, so it needs a llama.cpp checkout and a model you merged yourself, as described in [Exporting to GGUF](#exporting-to-gguf):

```ruby
model = adapter.merge(output_dir: './ruby-model')
model.export_to_ollama('ruby-model', llama_cpp: '~/src/llama.cpp') # => "ruby-model"
```

How to ask the model depends on the format of the dataset it was trained on:

| Trained on    | Ask with                                 | Example                                                    |
| ------------- | ---------------------------------------- | ---------------------------------------------------------- |
| `text`        | A prompt written as in the training data | `ollama run ruby-model $'User: How do I ...?\nAssistant:'` |
| `instruction` | The instruction alone                    | `ollama run ruby-model 'Explain what Array#map does'`      |
| `messages`    | A chat                                   | `ollama run ruby-model`, or Ollama's chat API              |

The same question gets the same answer every time, as with `#generate`: the model is registered with `temperature 0`, where Ollama samples by default. For varied answers, give another
`temperature` with a request to Ollama's API, or by `/set parameter temperature 0.8` in `ollama run`.

For an instruction with an `input`, put the input under its heading: `$'Add the numbers\n\n### Input:\n1 and 2'`.

Registering a name Ollama already has is an error. To register a model again after retraining it, pass `replace: true`:

```ruby
model.export_to_ollama('ruby-model', replace: true, llama_cpp: '~/src/llama.cpp')
```

The format is recorded when the adapter is merged. A model merged before RPEFT 0.8.0, from an adapter made with plain PEFT, or not by RPEFT has no such record and needs `chat_template:`:
`true` to chat with it through its chat template, `false` to pass prompts through as they are. Either also overrides the record.

`quantize:` and `llama_quantize:` work as in `export_gguf`, and `ollama:` gives the path of an `ollama` that is not on `PATH`.
The export works next to the model directory, so that disk needs room for the GGUF file, plus a 16-bit copy of the model for `:q6_k`, `:q5_k_m`, and `:q4_k_m`.
Its files are removed once Ollama has its own copy; `output_dir:` keeps the GGUF file and the Modelfile in a new or empty directory as well.

### Evaluating a model in Ollama

What an application talks to is no longer the adapter but a model merged from it, usually quantized, and prompted by Ollama. Quantizing changes some answers, the more so the smaller the file.
`RPEFT::Ollama.evaluate` scores that model on the same dataset as [`adapter.evaluate`](#evaluation), so the loss is known before it is put to use:

```ruby
adapter.evaluate('test.jsonl').fine_tuned_score # => 0.85

evaluation = RPEFT::Ollama.evaluate('ruby-model', 'test.jsonl')
evaluation.score # => 0.8
```

`scorer:`, `max_new_tokens:`, `limit:`, and the block work as in `adapter.evaluate`. Each of `evaluation.examples` has an `answer`, with `text`, `passed?`, `new_tokens`, and `cut_off?`,
beside its `prompt` and `expected`. If the score is too low, export with a larger `quantize:`, or none.

The model is asked as an application would ask it, with the settings it was registered with. `evaluation.sampled?` tells that it has a `temperature` other than 0, or none, so its score may change from one evaluation to the next.
A question too long for the model's context raises `RPEFT::GenerationError`, where Ollama would cut it without a word, as one before 0.12.6 still does.
The model must be registered for the format of the dataset, instruction or messages. Any chat model in Ollama can be scored on messages, so a stock one can be compared.

The score does not compare with that of `adapter.evaluate` on a dataset whose messages hold special tokens of the model as text, such as `<|im_end|>`, which only `adapter.evaluate` takes out,
or whose replies the chat template changes, such as by leaving out their reasoning, as only `adapter.evaluate` expects them changed.

Python is not used, so the machine only needs Ollama and the gem. The questions go to the server at `host:`, or `OLLAMA_HOST`, or this machine.
A model that Ollama runs in its cloud is refused, as even a server on this machine would send the questions there.

### Sharing on the Hugging Face Hub

Training writes a model card (`README.md`) into the adapter, in place of the template PEFT writes: the metadata the Hub uses to link it to its base model,
the settings it was trained with, and how to load it. The device and the losses stay in `rpeft_metadata.json`.
`adapter.merge` writes one into the merged model as well. Either is under its base model's license, and the dataset's terms may bind it too, which RPEFT cannot know.
Add `license:` to the adapter's card yourself before making it public; for a merged model, name it when merging:

```ruby
model = adapter.merge(output_dir: './ruby-model', license: 'apache-2.0')
```

A base model given as a local path is left out of the card, as it names nothing on the Hub and would publish a path of your machine.

`push_to_hub` uploads an adapter or a merged model to a repository on the [Hugging Face Hub](https://huggingface.co/docs/hub/index), creating it if needed, and returns its URL:

```ruby
adapter.push_to_hub('your-name/ruby-lora')                 # private
model.push_to_hub('your-name/ruby-model', private: false)  # public
```

The repository is private unless `private: false` is given, and a private upload to a repository that already exists and is public is refused.
Pushing to a repository again replaces its weight files, `config.json` or `adapter_config.json`, which say whether it holds a model or an adapter, and `rpeft_metadata.json`:
those the upload does not bring are deleted, so that an old one cannot be loaded in place of the new ones. Its other files stay.
RPEFT never handles your token: log in with `hf auth login`, or set `HF_TOKEN`, and the Hugging Face client finds it.
An upload publishes what the directory holds, so only a model or an adapter directory is taken, one with a `config.json` or an `adapter_config.json`,
and a directory holding a link, a hard link, a special file, or a name with control characters is refused, as is one that records a local base model path anywhere in it.
Hidden files and directories, such as `.env`, `.git`, and the checkpoints of an interrupted run, are left out.
Everything else in the directory is uploaded, so keep nothing there that is not part of the model.
These checks run before the upload starts, so push only a directory that no one else can write to meanwhile.
`rpeft_metadata.json` goes too, with the training options, the losses, and the time and device of the run. What it [records of the data](#telling-where-an-adapter-comes-from) is left out: the file names and SHA-256 digests
of the datasets, if recorded, the runs before, and the scores. `push_to_hub('your-name/ruby-lora', provenance: true)`, or `rpeft push --provenance`, uploads them too, such as for a team that is to trace the adapter.
A digest does not give the dataset away, but whoever has the same file, or can guess all of it, can tell that it was used.
A directory that holds a `.jsonl` file, such as a dataset or the answers of an evaluation, is refused.
What a model learned from its dataset goes with it as well, so check the dataset and the base model's license before making a repository public.

An adapter on the Hub loads by its id, as a model does, in the CLI as well (`--adapter your-name/ruby-lora`):

```ruby
adapter = RPEFT::LoRA::Adapter.load('your-name/ruby-lora')
adapter = RPEFT::LoRA::Adapter.load('someone/ruby-lora', revision: '3f2a9c1') # a branch, a tag, or a commit
```

RPEFT takes three files from the repository, the config, the weights as safetensors, and `rpeft_metadata.json`, and none of its code.
They go into a temporary directory that is removed when the program ends; `adapter.save` keeps them.
The adapter also names its base model, which is downloaded from the Hub when first used, gigabytes for a large one, and trusted like a model you name yourself.
So load adapters from people you trust, pin a commit with `revision:` so that what you tried stays what you run,
and see `adapter.base_model` before using it, or choose the base model with `base_model:`. An adapter whose base model is a path is refused without it.

### Environment check

`RPEFT.check` and `rpeft doctor` tell whether RPEFT can run here: the Python it found, the packages it needs and their versions, and the devices it can train on.
Run one after installing, and first when something fails to load:

```ruby
RPEFT.check # => a Hash describing Python, packages, and devices
```

The command prints the same as a report:

```console
$ rpeft doctor
Ruby:         4.1.0 (rpeft 0.21.0)
Python:       3.12.13 (/path/to/.venv/bin/python)
torch:        OK 2.13.0
transformers: OK 5.15.0
peft:         OK 0.20.0
datasets:     OK 5.0.1
accelerate:   OK 1.14.0
bitsandbytes: OK 0.50.2
Device:       mps (CUDA: no, MPS: yes)
llama.cpp:    OK /Users/you/src/llama.cpp
Quantizer:    OK /opt/homebrew/bin/llama-quantize
Ollama:       OK /usr/local/bin/ollama
Status:       OK
```

The bitsandbytes line, for training in 4-bit, the llama.cpp lines, for GGUF export, and the Ollama line are optional and never affect the status.
`rpeft doctor` exits with 1 when the status is not OK, so a script can rely on it.

### Errors

Python exceptions never surface raw. They are translated into `RPEFT::DependencyError`, `RPEFT::ModelLoadError`, `RPEFT::DatasetError`, `RPEFT::TrainingError`,
`RPEFT::MergeError`, or `RPEFT::GenerationError`, and the original Python error (with its traceback) stays reachable via `error.cause`.
For a `LoadedModel`, whose errors must not keep the model in memory, `error.cause` is an `RPEFT::PythonError`, which holds the Python exception as text:
its `type`, `message`, and `traceback`.
A failing llama.cpp tool or `ollama create` during an export raises `RPEFT::ExportError` with the end of the tool's output.
An upload to the Hugging Face Hub that fails raises `RPEFT::HubError`.
Invalid arguments are rejected in Ruby with `RPEFT::ConfigurationError` before the backend is called.

## CLI

The CLI covers the core of the lifecycle: training, a search of its options, merging, generation from a prompt, chat, evaluation, export to GGUF and Ollama,
and uploading to the Hugging Face Hub. Checkpoints are available from the Ruby API only.

```console
$ rpeft lora train \
    --model Qwen/Qwen2.5-Coder-0.5B \
    --dataset ruby_answers.jsonl \
    --rank 8 \
    --epochs 10 \
    --output ruby-lora
```

`--eval-dataset` measures the validation loss after every epoch, and `--early-stopping-patience` stops once it no longer falls and keeps the best epoch.
`--eval-split 0.1` holds out a tenth of `--dataset` instead of reading a second file:

```console
$ rpeft lora train \
    --model Qwen/Qwen2.5-Coder-0.5B \
    --dataset train.jsonl \
    --eval-dataset validation.jsonl \
    --epochs 10 \
    --early-stopping-patience 2 \
    --output ruby-lora
Adapter saved to /path/to/ruby-lora
Training loss (average): 0.4123
Validation loss: 0.8811 (epoch 4, the lowest; stopped early after epoch 6 of 10)
```

`rpeft lora search` trains once for every combination of the values given and keeps the best adapter, as [`RPEFT::LoRA.search`](#searching-the-options) does:

```console
$ rpeft lora search \
    --model Qwen/Qwen2.5-Coder-0.5B \
    --dataset train.jsonl \
    --eval-split 0.1 \
    --learning-rate 1e-4,2e-4,5e-4,1e-3 \
    --epochs 10 \
    --early-stopping-patience 2 \
    --output best-lora
```

`--rank`, `--alpha`, `--dropout`, `--learning-rate`, and `--epochs` take several values, separated by commas; one given a single value is the same for every run, and so are the other options, which are those of `rpeft lora train`.
`--output` must be new or empty. Ctrl-C ends the search and leaves the best adapter so far there.

```console
$ rpeft lora merge \
    --adapter ruby-lora \
    --output ruby-model
```

`--dry-run` checks the dataset as `RPEFT::LoRA.check_dataset` does instead of training, so `--output` is not needed, and exits with 1 when the dataset would not pass, as when a record would stop training or every example would be skipped:

```console
$ rpeft lora train --dry-run \
    --model Qwen/Qwen2.5-Coder-0.5B \
    --dataset ruby_answers.jsonl
Format:    text, 40 examples
Tokens:    min 23, median 37, max 65 (max_length 512)
Skipped:   none
Errors:    none
```

With `--eval-dataset`, both datasets are checked, and whether their formats can be used together. With `--eval-split`, it prints how many examples are trained on and held out.

`lora merge` reads the base model from the metadata recorded in the adapter directory; pass `--model` to override it (for example, for adapters produced by plain PEFT).
`--license` names the license for the model card.

```console
$ rpeft generate \
    --model ruby-model \
    --prompt $'User: How do I find the minimum value in an array?\nAssistant:'
```

`--model` also accepts a Hugging Face model id, so the same command shows the base model's output for comparison.
`--temperature`, `--top-p`, and `--seed` are the CLI equivalents of the sampling options above, and `--quantization nf4` loads the model in 4-bit.
Passing `--adapter` instead generates with the adapter applied on top of its base model, without merging:

```console
$ rpeft generate \
    --adapter ruby-lora \
    --prompt $'User: How do I find the minimum value in an array?\nAssistant:'
```

`--quantization` does not go with `--adapter`, which loads its base model as it was trained.

`rpeft chat` takes the same options and holds a conversation, with the model loaded once and each reply printed as it is written:

```console
$ rpeft chat --model Qwen/Qwen2.5-0.5B-Instruct
Type a message. /clear starts over, /exit or Ctrl-D ends.
> What is Ruby?
```

Ctrl-C stops a reply and leaves it out of the conversation. `--system` gives a system message, and a reply ends after 512 tokens unless `--max-new-tokens` says otherwise.
The whole conversation is sent with every message, so start over with `/clear` before it outgrows the model's context. Read from a pipe, each line is a message and only the replies are printed to stdout.
It suits a model trained on chats; one trained on text or instruction examples answers better to a prompt written like those, given to `rpeft generate`.

`rpeft evaluate` scores an adapter and its base model on an evaluation dataset as `#evaluate` does, by exact match, and prints both scores:

```console
$ rpeft evaluate \
    --adapter ruby-lora \
    --dataset test.jsonl \
    --output answers.jsonl
Base model: 1/20 (5%), 18 cut off by --max-new-tokens
Adapter:    17/20 (85%)
Answers saved to /path/to/answers.jsonl
```

`--output` writes every example and both answers as JSONL to a file it creates, readable by its owner alone, so the answers can be read through after a run.
It refuses a path already taken, and keeps the examples done when the evaluation is interrupted. `--model`, `--max-new-tokens`, `--limit`, and `--device` work as in `#evaluate`.

`--against` [compares](#comparing-with-an-earlier-evaluation) with an earlier evaluation, a file that `--output` wrote:

```console
$ rpeft evaluate \
    --adapter support-v2 \
    --dataset test.jsonl \
    --against support-v1.jsonl
Base model: 1/200 (1%), 180 cut off by --max-new-tokens
Adapter:    178/200 (89%)
Earlier:    170/200 (85%)
12 fixed, 4 broken
Broken: 17, 58, 102, 140
```

The numbers are those of the examples in the dataset, blank lines aside, and of the lines `--output` writes. With `--fail-if-worse`, the command exits with 3 if the score fell, so that a CI job fails and can tell it from an error, which exits with 1.

`--record` adds the scores to the metadata of the adapter, which `rpeft lora show` [shows](#telling-where-an-adapter-comes-from), and `--provenance` the file name and digest of the dataset with them.

With `--ollama` in place of `--adapter`, it scores a model [as Ollama runs it](#evaluating-a-model-in-ollama), on the server `OLLAMA_HOST` names or this machine:

```console
$ rpeft evaluate \
    --ollama ruby-model \
    --dataset test.jsonl
Ollama:     16/20 (80%)
```

A merged model is exported to GGUF with `rpeft export gguf`, which takes the same choices as `export_gguf`:

```console
$ rpeft export gguf \
    --model ruby-model \
    --output ruby-model.gguf \
    --no-chat-template \
    --llama-cpp ~/src/llama.cpp
```

`rpeft export ollama` registers it with Ollama as `export_to_ollama` does, and takes the same choices, `--[no-]chat-template` among them:

```console
$ rpeft export ollama \
    --model ruby-model \
    --name ruby-model \
    --llama-cpp ~/src/llama.cpp
```

An adapter or a merged model is uploaded to the Hugging Face Hub with `rpeft push`, privately unless `--public` is given:

```console
$ rpeft push \
    --adapter ruby-lora \
    --repo your-name/ruby-lora
```

`rpeft doctor` and `rpeft version` are also available.

## Examples

Runnable end-to-end examples are available in [`examples`](https://github.com/koic/rpeft/tree/master/examples): one trains an adapter, merges it,
and compares the model's answers before and after, and another trains an adapter and evaluates it against its base model on questions it was not trained on.

## Architecture

The Ruby side is a thin layer. Each call goes through PyCall to the RPEFT backend, a Python package bundled with the gem and not a public API,
which drives the Python libraries that do the actual work on the selected device:

```mermaid
flowchart LR
  subgraph rubyside [Ruby]
    ruby[Ruby application] --> rpeft[RPEFT] --> pycall[PyCall]
    cli[RPEFT CLI] --> rpeft
  end
  subgraph pythonside [Python]
    backend[RPEFT backend]
    subgraph hf [Model libraries]
      direction TB
      peft[PEFT] --> transformers[Transformers] --> accelerate[Accelerate]
    end
    backend --> datasets[Datasets] & hf & torch[PyTorch]
    hf --> torch
  end
  subgraph devices [Device]
    device[CUDA / MPS / CPU]
  end
  pycall --> backend
  torch --> device
```

RPEFT CLI, RPEFT, and the RPEFT backend ship in the rpeft gem.
Arrows show what each part uses at run time, not package dependencies.

RPEFT does not reimplement Transformers or LoRA in Ruby, and it does not hide what fine-tuning is. It hides Python plumbing, not concepts.

For the same reason, adapters are saved and loaded by PEFT itself. An adapter directory is a standard PEFT adapter (`adapter_config.json` and `adapter_model.safetensors`) with
RPEFT's own metadata in `rpeft_metadata.json` alongside, so adapters trained with RPEFT load in Python with PEFT's `PeftModel.from_pretrained`, and `RPEFT::LoRA::Adapter.load` accepts
adapters produced by plain PEFT.

## Process model and limitations

RPEFT is designed for CLI, Rake tasks, batch jobs, and offline experiments. It is not designed to run inside web application workers:

- PyCall embeds a single Python interpreter in the Ruby process. Backend calls hold both the Python GIL and Ruby's GVL, so every Ruby thread in the process stalls until the call returns.
- Use RPEFT from the main thread only. Python works only from the thread that started it, and a process whose Python was started by another thread can crash as it exits.
- Do not fork the process after the backend has been initialized (Spring, Puma workers, and so on). The backend loads lazily, so forking before the first call is safe.
- Training keeps no checkpoints unless `checkpoints: true` is passed, so by default a crash during training loses that run's progress.

## Name

RPEFT stands for Ruby and PEFT, Parameter-Efficient Fine-Tuning: training a small number of added parameters
instead of the whole model. Of the PEFT methods, RPEFT covers LoRA, through Hugging Face's PEFT library.

## License

The gem is available as open source under the terms of the [MIT License](https://opensource.org/licenses/MIT).
