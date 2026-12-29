# frozen_string_literal: true

require 'fileutils'
require 'find'
require 'tmpdir'

module RPEFT
  # @api private
  module Directory
    module_function

    # Moves source to dest. An existing destination is replaced only when it contains one of the marker files,
    # i.e. when it looks like a previously saved artifact of the same kind.
    # Anything else is refused so that a mistyped path never deletes unrelated data.
    def move(source, dest, replace_markers: [])
      # A Model made from a Hugging Face Hub id has no local directory to move.
      raise Error, "nothing to save: #{source} is not a local directory" unless File.directory?(source)

      dest = File.expand_path(dest)
      if canonical(source) == canonical(dest)
        keep(dest)
        return dest
      end
      if inside?(source, dest) || inside?(dest, source)
        raise ConfigurationError, "cannot save #{File.expand_path(source)} to #{dest}: one directory contains the other"
      end

      if File.exist?(dest)
        unless replaceable?(dest, replace_markers)
          raise ConfigurationError, "destination already exists: #{dest} (RPEFT only replaces " \
                                    'directories it previously saved; remove it or pick another path)'
        end

        FileUtils.rm_rf(dest)
      end

      FileUtils.mkdir_p(File.dirname(dest))
      FileUtils.mv(source, dest)
      keep(source, dest)

      dest
    end

    # Makes dir ready to be written into, under the same rule as move: it must be missing, empty,
    # or an artifact RPEFT saved there before.
    def prepare(dir, markers:)
      dir = File.expand_path(dir)
      if File.exist?(dir) && !(File.directory?(dir) && (Dir.empty?(dir) || replaceable?(dir, markers)))
        raise ConfigurationError, "output directory is not empty: #{dir} (RPEFT only writes into empty directories " \
                                  'or ones it previously wrote; remove it or pick another path)'
      end

      refuse_links(dir) if File.exist?(dir)

      FileUtils.mkdir_p(dir)
      dir
    end

    # Raises when dir has something in it that leads elsewhere, so that writing into dir would change another file. A symbolic
    # link is refused wherever it points, as a file may yet be made there.
    def refuse_links(dir)
      Find.find(canonical(dir)) do |path|
        stat = File.lstat(path)
        next unless stat.symlink? || (stat.file? && stat.nlink > 1)

        raise ConfigurationError, "output_dir holds a link, through which another file would be changed: #{path}"
      end
    end

    # Raises when writing into dest could change source: when one holds the other, links in source included, or when dest
    # has a link in it, whether or not that leads into source.
    def refuse_overlap(source, dest)
      dest = canonical(dest)
      # The files of source may be links, as in a download of the Hub's client. A link to a directory could hold further
      # ones, and one to nothing could lead to a file the run is yet to make, so neither is taken.
      links = Find.find(canonical(source)).select { |path| File.symlink?(path) }
      astray = links.find { |path| !File.file?(path) }
      raise ConfigurationError, "the adapter holds a link that leads to no file: #{astray}" if astray

      [source, *links].each do |path|
        next unless dest == canonical(path) || inside?(path, dest) || inside?(dest, path)

        raise ConfigurationError, "output_dir #{dest} overlaps #{path}, part of the adapter trained further, which is kept; pick another path"
      end

      refuse_links(dest) if File.directory?(dest)
    end

    # Yields a temporary directory in parent and removes it, as Dir.mktmpdir does, but what ended the block, Ctrl-C
    # included, is raised even when the removal then fails with an error of its own.
    def staging(prefix, parent)
      pending = nil
      Dir.mktmpdir(prefix, parent) do |dir|
        yield dir
      rescue Exception => e # rubocop:disable Lint/RescueException
        pending = e
        raise
      end
    rescue SystemCallError
      raise unless pending

      raise pending, cause: pending.cause
    end

    # Makes a temporary directory that lasts until this process exits, unless move saves it. A child forked meanwhile
    # shares the list but made none of it, and leaves it alone.
    def temporary(prefix)
      unless @temporary
        @temporary = {}
        at_exit { remove_temporary }
      end

      dir = Dir.mktmpdir(prefix)
      @temporary[canonical(dir)] = [Process.pid, identity(dir)]
      dir
    end

    # Takes the paths off the list of what is removed at exit: what is at them from now on is the caller's.
    def keep(*paths)
      paths.each { |path| @temporary&.delete(canonical(path)) }
    end

    # Removes a temporary directory before the process exits. One that could not be removed is tried again then.
    def discard(dir)
      FileUtils.rm_rf(dir)
      keep(dir) unless File.exist?(dir)
    end

    # A directory the caller moved away without move may have another in its place, which is not one made here.
    def remove_temporary
      @temporary.each do |dir, made|
        FileUtils.rm_rf(dir) if made == [Process.pid, identity(dir)]
      rescue SystemCallError
        next
      end
    end

    def identity(dir)
      stat = File.lstat(dir)
      [stat.dev, stat.ino]
    end

    def replaceable?(dest, markers)
      markers.any? { |marker| File.exist?(File.join(dest, marker)) }
    end

    # Resolves symlinks in the part of the path that exists, so that two spellings of the same location
    # (such as /var and /private/var on macOS) compare equal even when the last components do not exist yet.
    def canonical(path)
      path = File.expand_path(path)
      return File.realpath(path) if File.exist?(path)

      parent = File.dirname(path)
      parent == path ? path : File.join(canonical(parent), File.basename(path))
    end

    def inside?(path, dir)
      canonical(path).start_with?("#{canonical(dir).chomp(File::SEPARATOR)}#{File::SEPARATOR}")
    end
  end
end
