# Examples

`train_and_merge.rb` runs the whole LoRA lifecycle in one script: it asks the base model a question, trains a LoRA adapter on
`ruby_answers.jsonl`, merges the adapter into the base model, and asks the merged model the same question.

## Running

From the repository root, with the Python environment described in the [top-level README](../README.md#installation):

```console
$ bundle exec ruby examples/train_and_merge.rb
```

The first run downloads `Qwen/Qwen2.5-Coder-0.5B` from the Hugging Face Hub (about 1 GB). Training takes about 10 seconds on an M4 Max and longer on smaller Apple Silicon chips.
Elsewhere the script uses CUDA when available and falls back to CPU, which is much slower. It can be re-run as is.

## Output

The output below comes from an Apple Silicon Mac (MPS); other devices or library versions may word the answers differently.
The question is the same before and after: `User: How do I find the minimum value in an array?\nAssistant:`.
It is not in `ruby_answers.jsonl`, so the answer shows what the model learned rather than what it memorized.
The base model answers with a step-by-step explanation:

```text
--- Before (base model) ---
 To find the minimum value in an array, you can use the following steps:

1. Initialize a variable to store the minimum value, let's call it `min_value`.
2. Iterate through each element in the array using a loop.
3. For each element, compare it with the current minimum
```

The fine-tuned model answers with a bare Ruby snippet and its result, the shape every answer in the dataset has:

```text
--- After (fine-tuned model) ---
 [1, 2, 3, 4, 5].min
# => 1
```

Training reports `trainable params: 540,672 || all params: 494,573,440 || trainable%: 0.1093` along the way: only about 0.11% of the parameters are updated.

## Running the model in Ollama

The merged model can go on to run in [Ollama](https://ollama.com), with no Python involved. This step is optional and needs a llama.cpp checkout,
as described in [Exporting to GGUF](../README.md#exporting-to-gguf). Register the model with Ollama:

```console
$ bundle exec rpeft export ollama \
    --model examples/ruby-model \
    --name ruby-model \
    --llama-cpp ~/src/llama.cpp
Registered with Ollama as ruby-model
Prompt it as in its training data: ollama run ruby-model 'PROMPT'
```

`ruby_answers.jsonl` is plain text, so the model expects its prompt as it was in training, and the export passes the prompt through as is
rather than wrapping it in the base model's chat template ([Running in Ollama](../README.md#running-in-ollama) covers the other dataset formats). Ask the same question:

```console
$ ollama run ruby-model $'User: How do I find the minimum value in an array?\nAssistant:'
 [1, 2, 3].min
# => 1
```

Ollama samples by default, so the array in the answer varies from run to run, while its shape stays the one the model learned.

## Evaluating the adapter

`train_and_evaluate.rb` measures what the fine-tuning changed. It trains an adapter on the same 40 questions, given as instruction records so that each answer
is set apart from its question, and asks it and its base model the 10 questions of `ruby_test.jsonl`, none of which is in the training data:

```console
$ bundle exec ruby examples/train_and_evaluate.rb
```

Training and the evaluation take about 30 seconds on an M4 Max. This is the output of one run on the same Mac; the adapter's scores vary a little from run to run:

```text
Answers to 10 questions the training did not see (higher is better):
                                         base model    adapter
Exactly the expected answer                    0/10       3/10
Is valid Ruby                                  0/10      10/10
Names the expected method, such as .min        1/10       9/10

--- How do I find the minimum value in an array? ---
Expected:   [3, 1, 2].min
            # => 1
Base model: To find the minimum value in an array, you can use the following code: ...
Adapter:    [-3, 4, 1, 3].min
            # => 1
```

The base model starts every answer with an explanation, most often for Python or JavaScript, and runs to the token limit, while the adapter answers each question with a line of Ruby and its result.
The first score passes only the expected snippet itself, so the adapter fails most questions on the example values it chose, such as `'hello'.reverse` for `'ruby'.reverse`.
The second asks Ruby's own parser, [Prism](https://github.com/ruby/prism), whether an answer is Ruby at all, and needs no expected answer for it. An answer cut off at the token limit does not count, as it never ended.
Prism comes with Ruby 3.3 and later; with an older Ruby and without the gem, the script leaves this score out.
The third comes from a `scorer:` that passes an answer naming the method the expected one calls. The one question the adapter still failed in this run, how to check if a number is odd, it answered with `3.even?`:
valid Ruby, and wrong. No score tells everything, so choosing what counts as right is part of evaluating a task.

The value after `# =>` is the model's guess, as the minimum above shows: it learned the shape of the answers, not to run Ruby. The script does not run the answers either.
Code a model wrote can do anything, so run it only where it can do no harm.

The adapter is saved as `ruby-instruction-lora/`, which `rpeft evaluate` scores from the command line by exact match:

```console
$ bundle exec rpeft evaluate --adapter examples/ruby-instruction-lora --dataset examples/ruby_test.jsonl --max-new-tokens 64
Base model: 0/10 (0%), 10 cut off by --max-new-tokens 64
Adapter:    3/10 (30%)
```

The adapter of `train_and_merge.rb` cannot be evaluated: it is trained on `ruby_answers.jsonl` as text records, which do not set an answer apart from its question.

## Files

- `train_and_merge.rb` and `train_and_evaluate.rb` are the scripts above.
- `ruby_test.jsonl` holds 10 more questions as instruction records, for the evaluation.
- `ruby_answers.jsonl` holds 40 programming questions, each answered with Ruby code only. Why its effect is easy to see is explained in the [Dataset section](../README.md#dataset).
- `ruby-lora/` is the trained adapter: its weights in `adapter_model.safetensors`, about 2 MB, plus its configuration and metadata.
- `ruby-model/` is the merged model, about 1 GB, which runs without the adapter.
- `ruby-instruction-lora/` is the adapter `train_and_evaluate.rb` trains on the instruction records.

`ruby-lora/`, `ruby-model/`, and `ruby-instruction-lora/` are created by the scripts and ignored by git. The export to Ollama leaves no file here: Ollama keeps its own copy of the model.
