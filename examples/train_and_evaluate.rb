# frozen_string_literal: true

# Whether fine-tuning made the model better at its task, measured:
#
#   ruby_answers.jsonl -> instruction records -> (train) -> LoRA adapter -> (evaluate) -> scores
#
# The adapter and its base model answer the questions of ruby_test.jsonl, which training never sees. Run from
# the repository root with a prepared Python environment:
#
#   bundle exec ruby examples/train_and_evaluate.rb

require 'json'
require 'rpeft'

BASE_MODEL = 'Qwen/Qwen2.5-Coder-0.5B'

# The questions of ruby_answers.jsonl as instruction records, so that each answer is set apart from its question:
# an adapter trained on text records cannot be evaluated, as nothing in them says which part is the answer.
records = File.foreach(File.expand_path('ruby_answers.jsonl', __dir__)).map { |line|
  question, answer = JSON.parse(line)['text'].delete_prefix('User: ').split("\nAssistant: ", 2)
  {instruction: question, output: answer}
}

puts "Device: #{RPEFT.device}"

adapter = RPEFT::LoRA.train(model: BASE_MODEL, dataset: records, rank: 8, alpha: 16, epochs: 10)
adapter.save(File.expand_path('ruby-instruction-lora', __dir__))
puts "Adapter: #{adapter.path}"

# Exact match passes only the expected snippet itself. The example values are the model's to choose, so this
# passes an answer that calls the method the expected one calls, such as .last, whatever it calls it on.
same_method = ->(expected, actual) { actual.scan(/\.\w+[?!]?/).include?(expected[/\.\w+[?!]?/]) }

evaluation = adapter.evaluate(File.expand_path('ruby_test.jsonl', __dir__), scorer: same_method, max_new_tokens: 64) { |example|
  puts "Evaluated #{example.number}/#{example.total}"
}

exact = ->(answer, example) { answer.text.strip == example.expected.strip }
total = evaluation.size
puts
puts "Exact match:  base model #{evaluation.examples.count { |e| exact.call(e.baseline, e) }}/#{total}, " \
     "adapter #{evaluation.examples.count { |e| exact.call(e.fine_tuned, e) }}/#{total}"
puts "Same method:  base model #{evaluation.examples.count { |e| e.baseline.passed? }}/#{total}, " \
     "adapter #{evaluation.examples.count { |e| e.fine_tuned.passed? }}/#{total}"

example = evaluation.examples.first
puts
puts "--- #{example.prompt[/### Instruction:\n(.+?)\n/, 1]} ---"
puts "Base model: #{example.baseline.text.lines.first(2).join.strip}#{' ...' if example.baseline.cut_off?}"
puts "Adapter:    #{example.fine_tuned.text.strip.gsub("\n", "\n            ")}"
