# frozen_string_literal: true

require 'json'

module RPEFT
  # The model card the Hugging Face Hub shows for a model or an adapter: README.md, with the metadata the Hub reads
  # as front matter, one `key: value` a line with the value written as JSON, which YAML reads as it is.
  module ModelCard
    FILE = 'README.md'

    module_function

    # A base model that is a local path names nothing on the Hub and would publish a path of this machine,
    # so the card links only a Hub id.
    def hub_base_model(base_model)
      base_model if Arguments.hub_id?(base_model)
    end

    def write(dir, front_matter:, body:)
      card = "---\n#{front_matter.compact.map { |key, value| "#{key}: #{JSON.generate(value)}" }.join("\n")}\n---\n\n#{body}"
      path = File.join(dir, FILE)
      # Something may already lie under this name. Writing through a link, or into a file that is a hard link, would put
      # the card over another file as well, so the name itself is replaced.
      File.delete(path) if File.symlink?(path) || File.file?(path)
      File.write(path, card)
    end
  end
end
