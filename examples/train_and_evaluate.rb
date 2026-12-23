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

begin
  # Ruby's parser, a part of Ruby from 3.3 on and a gem before.
  require 'prism'
rescue LoadError
  puts 'Prism is not installed (gem install prism), so whether the answers are valid Ruby is left out.'
end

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
# passes an answer that names the method the expected one calls, such as .last, whatever it calls it on.
same_method = ->(expected, actual) { actual.scan(/\.\w+[?!]?/).include?(expected[/\.\w+[?!]?/]) }

evaluation = adapter.evaluate(File.expand_path('ruby_test.jsonl', __dir__), scorer: same_method, max_new_tokens: 64) { |example|
  puts "Evaluated #{example.number}/#{example.total}"
}

exact = ->(answer, example) { answer.text.strip == example.expected.strip }
passed = ->(answer, _example) { answer.passed? }
# Valid is not right: this asks only whether the answer is Ruby. One cut off never ended, so it is no answer yet, though
# the part there is may parse.
valid_ruby = ->(answer, _example) { !answer.cut_off? && Prism.parse_success?(answer.text) }
row = ->(label, *columns) { puts [label.ljust(40), *columns.map { |column| column.rjust(10) }].join(' ') }
scores = lambda { |check|
  %i(baseline fine_tuned).map { |model| "#{evaluation.examples.count { |e| check.call(e.public_send(model), e) }}/#{evaluation.size}" }
}
puts
puts "Answers to #{evaluation.size} questions the training did not see (higher is better):"
row.call('', 'base model', 'adapter')
row.call('Exactly the expected answer', *scores.call(exact))
row.call('Is valid Ruby', *scores.call(valid_ruby)) if defined?(Prism)
row.call('Names the expected method, such as .min', *scores.call(passed))

example = evaluation.examples.first
# A model can write anything, escape sequences that act on the terminal included, so control characters are shown as \xNN.
visible = ->(text) { text.gsub(/[\x00-\x08\x0B-\x1F\x7F\u0080-\u009F]/) { |char| format('\\x%02X', char.ord) } }
indented = ->(answer) { visible.call(answer).strip.gsub("\n", "\n            ") }
puts
puts "--- #{example.prompt[/### Instruction:\n(.+?)\n/, 1]} ---"
puts "Expected:   #{indented.call(example.expected)}"
puts "Base model: #{visible.call(example.baseline.text).lines.first(2).join.strip}#{' ...' if example.baseline.cut_off?}"
puts "Adapter:    #{indented.call(example.fine_tuned.text)}"
