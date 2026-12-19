import json
import statistics

from . import _data, _models
from ._errors import stage

# How many findings of each kind are listed; the rest are only counted.
LIMIT = 20


def check_dataset(config):
    """Reads a dataset as training does, with the tokenizer alone, and reports what training would do with each record.

    Every line of the file goes through what training runs on it, the JSON parsing included, and a line that would stop
    training is collected as an error instead of stopping the check. The messages are RPEFT's own, never the text
    of an exception, which a tokenizer or chat template may fill with the dataset's contents.
    """
    with stage("model_load"):
        tokenizer = _models.load_tokenizer(config["model"], trust_remote_code=config.get("trust_remote_code", False))

    with stage("dataset"):
        dataset_format = config["dataset_format"]
        train_on_prompt = config.get("train_on_prompt", False)
        fields = _data.fields_for(dataset_format, config.get("text_field", "text"))
        add_special_tokens, eos, content_length = _data.encoding_rules(tokenizer, dataset_format, config["max_length"])

        report = Report()
        # Each line is decoded on its own, so that one not in UTF-8 is reported rather than ending the check. The lines
        # are split where training's text-mode reading splits them, so that the line numbers agree.
        with open(config["dataset_path"], "rb") as source:
            lines = source.read().splitlines()
        for line_number, raw in enumerate(lines, 1):
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                line = None
            # Blank as training's str.strip judges it, which a line not in UTF-8 never is.
            if line is not None and not line.strip():
                continue
            report.records += 1
            position = {"line": line_number, "record": report.records}

            problem = None
            record = None
            if line is None:
                problem = ("encoding", "is not valid UTF-8")
            else:
                try:
                    record = json.loads(line)
                except RecursionError:
                    problem = ("json", "is nested too deeply to be read")
                except ValueError:
                    problem = ("json", "is not valid JSON")
            if problem is None:
                try:
                    segments = _data.record_segments(tokenizer, record, dataset_format, fields, train_on_prompt)
                    example = _data.encode_example(
                        tokenizer, segments, add_special_tokens, content_length, train_on_prompt, eos
                    )
                    length = _untruncated_length(tokenizer, segments, add_special_tokens, eos)
                except Exception as error:
                    problem = _classify(error, record, fields)

            if problem is not None:
                report.add("errors", position, *problem)
            elif example is None:
                report.lengths.append(length)
                report.add("skipped", position)
            else:
                report.lengths.append(length)
                report.kept += 1

        return report.to_dict()


class Report:
    def __init__(self):
        self.records = 0
        self.kept = 0
        self.lengths = []
        self.findings = {"errors": [], "skipped": []}
        self.counts = {"errors": 0, "skipped": 0}

    def add(self, category, position, kind=None, message=None):
        self.counts[category] += 1
        if len(self.findings[category]) < LIMIT:
            finding = dict(position)
            if kind is not None:
                finding.update(kind=kind, message=message)
            self.findings[category].append(finding)

    def to_dict(self):
        tokens = None
        if self.lengths:
            tokens = {
                "min": min(self.lengths),
                "median": statistics.median_low(self.lengths),
                "max": max(self.lengths),
            }
        return {
            "records": self.records,
            "kept": self.kept,
            "tokens": tokens,
            "errors": self.findings["errors"],
            "error_count": self.counts["errors"],
            "skipped": self.findings["skipped"],
            "skipped_count": self.counts["skipped"],
        }


def _untruncated_length(tokenizer, segments, add_special_tokens, eos):
    # The length the example would have with no max_length, by the rules training encodes it with, its EOS included.
    text = "".join(segment for segment, _ in segments)
    return len(_models.encode(tokenizer, text, add_special_tokens)) + (1 if eos is not None else 0)


def _classify(error, record, fields):
    """An RPEFT-written kind and message for what stopped a record, which training would have raised."""
    if not isinstance(record, dict):
        return "record", "is not a JSON object"
    missing = [field for field in fields if field not in record]
    if isinstance(error, KeyError) and missing:
        return "field", 'lacks the "%s" field' % missing[0]
    if isinstance(error, ValueError):
        message = str(error)
        if message.startswith("message role must be one of"):
            return "role", "has a message whose role is not system, user, or assistant"
        if message.startswith("the chat template renders earlier turns differently"):
            return (
                "template",
                "is rendered differently by the chat template once a reply follows, so RPEFT cannot locate the "
                "replies to train on them alone; train_on_prompt: true trains on the whole transcript",
            )
    return "unreadable", "could not be rendered or tokenized (%s)" % type(error).__name__
