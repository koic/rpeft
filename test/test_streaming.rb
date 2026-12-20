# frozen_string_literal: true

require 'test_helper'

class TestStreaming < RPEFTTest
  CHAT = [{role: 'user', content: 'hi'}].freeze

  def setup
    super
    @workdir = Dir.mktmpdir('rpeft_test')
    File.write(File.join(@workdir, 'adapter_config.json'), '{}')
    File.write(File.join(@workdir, 'adapter_model.safetensors'), '')
  end

  def teardown
    FileUtils.remove_entry(@workdir)
    super
  end

  def test_every_way_to_generate_gives_the_text_to_a_block_and_returns_the_whole
    model = RPEFT::Model.new(path: 'fake/model')
    adapter = RPEFT::LoRA::Adapter.load(@workdir, base_model: 'fake/base')
    loaded = model.open

    [model, adapter, loaded].each do |target|
      [[:generate, 'User: hi'], [:chat, CHAT]].each do |method, input|
        pieces = []
        result = target.public_send(method, input) { |text| pieces << text }

        assert_equal 'fake completion', result
        assert_equal 'fake completion'.chars, pieces
        assert_equal 'fake completion', target.public_send(method, input)
      end
    end
  end

  def test_the_command_prints_what_it_printed_without_streaming
    ['', 'answer', "answer\n", "answer\n\n", "\n", "a\e[2Jb\r\nc", "\u65E5\u672C\u8A9E\n"].each do |completion|
      RPEFT.backend = FakeBackend.new(responses: {generate: {'completion' => completion}})
      expected = StringIO.new
      expected.puts completion.gsub("\e", '\\x1B').gsub("\r", '\\x0D')

      status, out, = run_cli(['generate', '--model', 'fake/model', '--prompt', 'hi'])

      assert_equal [0, expected.string], [status, out], completion.inspect
    end
  end
end
