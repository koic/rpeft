"""Shows control characters in what the Python libraries print about a model, instead of printing them.

Their log messages and warnings quote values of the model's files and go to the terminal past the Ruby side, so an
escape sequence in a file would act on the terminal. The text is replaced last, once it is complete: log records
stay as they were made, for the filters and handlers of any other Python code in the process, and what a filter
hides stays hidden. The streams are left alone, as progress bars move the cursor with control characters.
"""

import logging
import re
import warnings

# Those RPEFT::CLI::Command#printable shows this way too, leaving tabs and line breaks alone.
_CONTROL = r"[\x00-\x08\x0b-\x1f\x7f-\x9f]"
# Transformers sets parts of its messages in these: reset, bold, dim, italic, and text colors. They change how text
# looks and nothing else, whoever wrote them; hiding text (8), for one, is not among them.
_STYLE = r"\x1b\[(?:[0-3]|[39][1-7]|38;5;208)m"


def printable(text, keep_styles=False):
    pattern = "%s|%s" % (_STYLE, _CONTROL) if keep_styles else _CONTROL
    return re.sub(pattern, _show, text)


def _show(match):
    matched = match.group()
    return "\\x%02X" % ord(matched) if len(matched) == 1 else matched


class _PrintableFormatter(logging.Formatter):
    def __init__(self, formatter):
        super().__init__()
        self._formatter = formatter or logging.Formatter()

    def format(self, record):
        return printable(self._formatter.format(record), keep_styles=True)


def install():
    """Covers warnings, and the handler Python falls back to for loggers without one, such as those of PEFT."""
    format_warning = warnings.formatwarning
    warnings.formatwarning = lambda *args, **kwargs: printable(format_warning(*args, **kwargs))
    _cover(logging.lastResort)


def cover_transformers():
    """Covers the handler Transformers gives itself. Called once it is imported; a handler added to it stays as it is."""
    from transformers.utils import logging as transformers_logging

    _cover(getattr(transformers_logging, "_default_handler", None))


def _cover(handler):
    if handler is not None and not isinstance(handler.formatter, _PrintableFormatter):
        handler.setFormatter(_PrintableFormatter(handler.formatter))
