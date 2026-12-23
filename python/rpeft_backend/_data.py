import json
import math
import sys

from . import _chat, _models
from ._errors import BackendError, stage

IGNORED = -100
# Not the seed of the run, so that runs with different ones are evaluated on the same examples.
SPLIT_SEED = 42

# The record fields each backend format reads. text_field stands in for the configurable text column.
FIELDS = {"text": ("text_field",), "completion": ("prompt", "completion"), "messages": ("messages",)}


def load_tokenized_dataset(
    path, tokenizer, text_field, max_length, dataset_format="text", train_on_prompt=False, name="dataset"
):
    """Returns the tokenized dataset and the number of examples left out of it.

    Every example carries its own labels: the prompt positions hold IGNORED unless train_on_prompt is set,
    so the loss covers only what the model is meant to write. name tells the datasets apart in messages.
    """
    with stage("dataset"):
        from datasets import Dataset

        # Built in memory rather than with load_dataset("json", ...), which writes an Arrow copy of every
        # file into the Hugging Face cache. Each run reads a fresh file, so that copy would never be reused.
        records = read_jsonl(path)
        fields = fields_for(dataset_format, text_field)
        _check_fields(records, fields)

        add_special_tokens, eos, content_length = encoding_rules(tokenizer, dataset_format, max_length)

        examples = []
        for record in records:
            segments = record_segments(tokenizer, record, dataset_format, fields, train_on_prompt)
            example = encode_example(tokenizer, segments, add_special_tokens, content_length, train_on_prompt, eos)
            if example is not None:
                examples.append(example)

        skipped = len(records) - len(examples)
        reason = (
            "no answer left to train on: a transcript without an assistant reply after its first message, "
            "or an answer cut off by max_length %d" % max_length
        )
        if not examples:
            raise BackendError("dataset", "every example in %s has %s" % (name, reason))
        if skipped:
            print(
                "rpeft: skipped %d of %d examples in %s with %s" % (skipped, len(records), name, reason),
                file=sys.stderr,
            )

        return Dataset.from_list(examples), skipped


def hold_out(dataset, share):
    """Splits share of a tokenized dataset off for evaluation and returns what is left to train on, and that share.

    The same dataset and share always hold out the same examples, so a resumed run goes on with its own split.
    """
    with stage("dataset"):
        # As Datasets rounds; RPEFT::Dataset.split_sizes is the same rule for the dry run.
        held = math.ceil(share * len(dataset))
        if held >= len(dataset):
            raise BackendError(
                "dataset", "eval_split %g holds out %d of %d examples, which leaves none to train on" % (share, held, len(dataset))
            )

        parts = dataset.train_test_split(test_size=share, shuffle=True, seed=SPLIT_SEED, load_from_cache_file=False)
        trained = {_identity(example) for example in parts["train"]}
        repeated = sum(_identity(example) in trained for example in parts["test"])
        if repeated:
            print(
                "rpeft: %d of the %d examples held out also occur among those trained on, "
                "so the validation loss looks better than it is" % (repeated, held),
                file=sys.stderr,
            )
        return parts["train"], parts["test"]


def _identity(example):
    return tuple(example["input_ids"]), tuple(example["labels"])


def encoding_rules(tokenizer, dataset_format, max_length):
    """Whether examples get the tokenizer's special tokens, the EOS appended to each, and the length left for the rest.

    Shared with the dataset check, so that it encodes examples exactly as training does.
    """
    add_special_tokens = not (dataset_format == "messages" and _chat.writes_special_tokens(tokenizer))
    # A rendered transcript closes every reply itself when it has an end marker (see _chat.render). Plain text has
    # none, so without an EOS the model never sees where an answer ends and may keep generating until max_new_tokens.
    eos = tokenizer.eos_token_id if dataset_format != "messages" else None
    content_length = max_length - 1 if eos is not None else max_length
    return add_special_tokens, eos, content_length


def fields_for(dataset_format, text_field):
    return [text_field if field == "text_field" else field for field in FIELDS[dataset_format]]


def _check_fields(records, fields):
    available = set()
    for record in records:
        available.update(record)
    for field in fields:
        if field not in available:
            raise BackendError(
                "dataset",
                "field '%s' not found in dataset (available: %s)" % (field, ", ".join(sorted(available))),
            )


def record_segments(tokenizer, record, dataset_format, fields, train_on_prompt):
    # (text, trainable) pairs whose concatenation is the whole example.
    if dataset_format == "messages":
        if train_on_prompt:
            return [(_chat.render(tokenizer, record[fields[0]]), True)]
        return _chat.segments(tokenizer, record[fields[0]])
    if dataset_format == "completion":
        return [(record[fields[0]], False), (record[fields[1]], True)]
    return [(record[fields[0]], True)]


def encode_example(tokenizer, segments, add_special_tokens, content_length, train_on_prompt, eos):
    def tokenize(text):
        return _models.encode(tokenizer, text, add_special_tokens, max_length=content_length)

    # The example is tokenized as a whole, so every token is the one the model sees in the full text.
    # Tokenizing segments one by one would not do: a SentencePiece tokenizer marks the start of each piece
    # with a space, turning an answer "hello" into " hello". A segment ends where the text up to its end,
    # tokenized on its own as the prompt is at inference, stops matching the whole.
    text = "".join(segment for segment, _ in segments)
    input_ids = tokenize(text)
    labels = []
    answers = []
    start = 0
    offset = 0
    for segment, trainable in segments:
        offset += len(segment)
        end = len(input_ids) if offset == len(text) else max(start, _common_prefix(tokenize(text[:offset]), input_ids))
        ids = input_ids[start:end]
        labels.extend(ids if trainable or train_on_prompt else [IGNORED] * len(ids))
        answers.extend([trainable] * len(ids))
        start = end

    if eos is not None:
        input_ids.append(eos)
        labels.append(eos)

    # Without prompt training, an answer cut away entirely leaves an example that teaches nothing but to stop.
    answer_cut_away = any(trainable and segment for segment, trainable in segments) and not any(answers)
    if (not train_on_prompt and answer_cut_away) or all(label == IGNORED for label in labels):
        return None

    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def _common_prefix(ids, other):
    length = 0
    for left, right in zip(ids, other):
        if left != right:
            break
        length += 1
    return length


def read_jsonl(path, limit=None):
    """The records of a JSONL file, blank lines skipped; with limit, the first that many, the rest left unread."""
    records = []
    with open(path, encoding="utf-8") as lines:
        for lineno, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise BackendError("dataset", "line %d is not valid JSON: %s" % (lineno, error))
            if limit is not None and len(records) >= limit:
                break
    return records
