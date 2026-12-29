# frozen_string_literal: true

require 'json'

module RPEFT
  module Ollama
    # @api private
    #
    # Asks an Ollama server over HTTP, with one connection for all the requests of a block. net/http is left to the caller to
    # require, as nothing else in the gem speaks HTTP.
    class Client
      DEFAULT_HOST = '127.0.0.1'
      DEFAULT_PORT = 11_434
      OPEN_TIMEOUT = 10
      # Far more than the longest answer, or what /api/show tells of a model.
      MAX_ANSWER_BYTES = 64 * 1024 * 1024
      # Asked for as it is: the limit would otherwise be on what is sent rather than on what it unpacks to.
      HEADERS = {'Content-Type' => 'application/json', 'Accept-Encoding' => 'identity'}.freeze
      # What a server is told to listen on is no address to ask.
      ANY_ADDRESS = {'0.0.0.0' => '127.0.0.1', '[::]' => '[::1]'}.freeze

      # An answer with another status than 200.
      class Refused < StandardError
        attr_reader :status

        def initialize(status, message)
          super(message)
          @status = status
        end
      end

      class << self
        # The address given, or else that of OLLAMA_HOST, or else Ollama's own, read as Ollama's client reads it.
        def address(host, env: ENV)
          unless host.nil? || (host.is_a?(String) && !host.strip.empty?)
            raise ConfigurationError, "host must be the address of an Ollama server, got #{host.inspect}"
          end

          given = (host || env['OLLAMA_HOST']).to_s.strip
          # Ollama's client takes a port on its own too.
          given = "#{DEFAULT_HOST}#{given}" if given.empty? || given.match?(/\A:\d/)
          # An IPv6 address on its own.
          given = "[#{given}]" if given.match?(/\A\h*:\h*:[\h:]*\z/)

          uri = given.match?(%r|\A[A-Za-z][\w+.-]*://|) ? parse(given) : parse_without_scheme(given)
          uri.host = ANY_ADDRESS.fetch(uri.host, uri.host)
          uri.path = uri.path.chomp('/')
          uri
        end

        private

        def parse(given)
          uri = URI.parse(given)
          return uri if uri.is_a?(URI::HTTP) && !uri.host.to_s.empty? && [uri.userinfo, uri.query, uri.fragment].none?

          raise URI::InvalidURIError
        rescue URI::Error
          # Not repeated, nor kept as the cause, as it may hold a password.
          raise ConfigurationError, 'host or OLLAMA_HOST must be the address of an Ollama server, such as http://127.0.0.1:11434, without a user name or a query', cause: nil
        end

        # The port is then Ollama's rather than that of HTTP.
        def parse_without_scheme(given)
          uri = parse("http://#{given}")

          # Ollama's client takes the name for its cloud, where the questions of a dataset are not to go by a shorthand.
          if uri.host.casecmp?('ollama.com')
            raise ConfigurationError, "#{given} is Ollama's cloud; to send the questions there, give it as https://ollama.com"
          end

          uri.port = DEFAULT_PORT unless given[%r|\A[^/]*|].match?(/:\d+\z/)
          uri
        end
      end

      def initialize(address)
        @address = address
      end

      # Yields with the server connected. Leaving the block, by an Interrupt too, closes the connection, upon which Ollama
      # stops an answer under way.
      def open
        http = Net::HTTP.new(@address.hostname, @address.port)
        http.use_ssl = @address.is_a?(URI::HTTPS)
        http.open_timeout = OPEN_TIMEOUT
        # Loading a model can take minutes.
        http.read_timeout = nil

        connect(http)
        @http = http

        yield
      ensure
        @http = nil
        http.finish if http&.started?
      end

      # The JSON object the server answers with; Refused for another status than 200.
      def post(path, body)
        request = Net::HTTP::Post.new("#{@address.path}#{path}", HEADERS)
        request.body = JSON.generate(body)
        content = +''
        too_long = false
        response = @http.request(request) { |given|
          given.read_body do |part|
            content << part
            next unless content.bytesize > MAX_ANSWER_BYTES

            too_long = true
            # First, as net/http would otherwise wait for the rest of this part before it lets go.
            @http.finish
            raise IOError
          end
        }
        answer = parse(content)
        raise Refused.new(response.code.to_i, error(answer) || "HTTP status #{response.code}") unless response.code == '200'
        raise GenerationError, "the server at #{@address} did not answer as Ollama does" unless answer

        answer
      rescue SystemCallError, IOError, Net::ProtocolError, Net::HTTPBadResponse, OpenSSL::SSL::SSLError => e
        raise GenerationError, "the server at #{@address} answered with more than #{MAX_ANSWER_BYTES / 1024 / 1024} MB" if too_long

        raise GenerationError, "the connection to Ollama at #{@address} failed: #{e.message}"
      end

      private

      def connect(http)
        http.start
      rescue SystemCallError, SocketError, Net::OpenTimeout, OpenSSL::SSL::SSLError => e
        raise DependencyError, "no Ollama server at #{@address}: #{e.message}"
      end

      def parse(body)
        answer = JSON.parse(body.force_encoding(Encoding::UTF_8))

        answer if answer.is_a?(Hash)
      rescue JSON::ParserError
        nil
      end

      def error(answer)
        answer['error'] if answer && answer['error'].is_a?(String)
      end
    end
  end
end
