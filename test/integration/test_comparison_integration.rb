# frozen_string_literal: true

require 'test_helper'

# Compares two adapters of a tiny model with random weights. As such adapters answer nothing right, the dataset is made of
# their own answers.
class TestComparisonIntegration < Minitest::Test
  TINY_MODEL = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
  WORDS = %w(ruby gem rake hash proc loop yield block).freeze

  def setup
    skip('set RPEFT_INTEGRATION=1 to run integration tests') unless ENV['RPEFT_INTEGRATION'] == '1'

    RPEFT.backend = nil
    @workdir = Dir.mktmpdir('rpeft_integration')
  end

  def teardown
    RPEFT.backend = nil
    FileUtils.remove_entry(@workdir) if @workdir
  end

  def test_tells_what_the_next_adapter_fixes_and_breaks
    earlier = train('earlier', 'red blue')
    later = train('later', 'one two')
    probes = WORDS.map { |word| {instruction: "Say #{word}", output: 'nothing'} }
    given = [earlier, later].map { |adapter| evaluate(adapter, probes).examples.map { |example| example.fine_tuned.text.strip } }
    usable = given.first.zip(given.last).each_index.select { |index| given.none? { |texts| texts[index].empty? } && given.first[index] != given.last[index] }

    assert_operator usable.size, :>=, 2, "the adapters answer too much alike: #{given.inspect}"

    broken, fixed = usable
    records = [probes[broken].merge(output: given.first[broken]), probes[fixed].merge(output: given.last[fixed]), {instruction: 'Say it', output: 'nothing'}]
    before, after = [earlier, later].map { |adapter| evaluate(adapter, records) }

    assert_equal([[true, false, false], [false, true, false]], [before, after].map { |evaluation| evaluation.examples.map { |example| example.fine_tuned.passed? } })

    [before, before.save(File.join(@workdir, 'before.jsonl'))].each do |kept|
      comparison = after.compare(kept)

      assert_equal([[1], [2]], [comparison.broken, comparison.fixed].map { |changes| changes.map { |change| change.example.number } })
      assert_equal([given.first[broken], given.last[broken]], [comparison.broken.first.before, comparison.broken.first.after].map { |answer| answer.text.strip })
      assert_equal([given.first[fixed], given.last[fixed]], [comparison.fixed.first.before, comparison.fixed.first.after].map { |answer| answer.text.strip })
      refute_predicate comparison, :worse?
    end
  end

  private

  def train(name, answer)
    RPEFT::LoRA.train(
      model: TINY_MODEL, dataset: WORDS.map { |word| {instruction: "Say #{word}", output: answer} }, output_dir: File.join(@workdir, name),
      rank: 8, epochs: 30, batch_size: 4, learning_rate: 5e-2, max_length: 64, device: :cpu
    )
  end

  def evaluate(adapter, records)
    adapter.evaluate(records, max_new_tokens: 8, device: :cpu)
  end
end
