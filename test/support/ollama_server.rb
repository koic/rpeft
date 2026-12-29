# frozen_string_literal: true

require 'json'
require 'socket'
require 'timeout'

# Stands in for an Ollama server: records each request and answers from what it was given, on a port of its own.
#
# show is the answer to /api/show. Each of answers is one to a question: a String for its text, a Hash for more of it, or an
# Array of a status and a body, taken as it is.
class OllamaServer
  Request = Struct.new(:path, :body)

  attr_reader :requests, :port

  def initialize(show: {'template' => '{{ .Prompt }}', 'parameters' => 'temperature 0'}, answers: [])
    @show = show
    @answers = answers.dup
    @requests = []
    @left = Queue.new
    @server = TCPServer.new('127.0.0.1', 0)
    @port = @server.addr[1]
    @thread = Thread.new { serve }
  end

  def host
    "127.0.0.1:#{port}"
  end

  # The requests that ask a question.
  def questions
    requests.reject { |request| request.path.end_with?('/api/show') }
  end

  # Waits for the client to close its connection; Timeout::Error if it does not.
  def wait_until_left
    Timeout.timeout(10) { @left.pop }
  end

  def stop
    @thread.kill
    @thread.join
    @server.close
  end

  private

  def serve
    loop do
      socket = @server.accept
      while (request = read(socket))
        requests << request
        status, body, headers = respond(request)
        body = JSON.generate(body) unless body.is_a?(String)
        socket.write("HTTP/1.1 #{status} Status\r\nContent-Length: #{body.bytesize}\r\n#{headers}\r\n#{body}")
      end
    rescue Errno::EPIPE, Errno::ECONNRESET
      # The client left in the middle of an answer.
      nil
    ensure
      socket&.close
      @left << true
    end
  end

  def read(socket)
    line = socket.gets or return
    headers = {}
    while (header = socket.gets.chomp) != ''
      name, value = header.split(': ', 2)
      headers[name.downcase] = value
    end

    Request.new(line.split[1], JSON.parse(socket.read(headers.fetch('content-length').to_i)))
  end

  def respond(request)
    return @show.is_a?(Array) ? @show : [200, @show] if request.path.end_with?('/api/show')

    answer = @answers.shift
    return answer if answer.is_a?(Array)

    more = answer.is_a?(Hash) ? answer : {'text' => answer}
    text = more.fetch('text')
    given = request.path.end_with?('/api/chat') ? {'message' => {'role' => 'assistant', 'content' => text}} : {'response' => text}
    [200, {'done_reason' => 'stop', 'eval_count' => 3, **given, **more.except('text')}]
  end
end
