"""Tells examples that repeat each other, contradict each other, or are in the evaluation dataset as well.

Examples are compared by the token ids and labels training is given, never by their records, so nothing a chat template,
a field, or max_length does can make them seem alike. Digests are kept rather than the tokens, for large datasets.
"""

import hashlib
import json

from . import _data


class Examples:
    def __init__(self, evaluation=None):
        self._evaluation = evaluation
        self._first = {}
        self._first_complete = {}
        # By prompt, the first two distinct answers: whatever a later one is, at least one of them differs from it.
        self._answers = {}

    def add(self, example, turn, position, complete):
        """Remembers an example and returns the warning it deserves as (kind, position of the other), or None.

        turn is its (prompt, answer) as last_turn gives them, or None. complete tells one that max_length did not cut.
        A cut one may have lost what tells it from another, so it can only be the same example for training.
        """
        whole = _digest([example["input_ids"], example["labels"]])
        prompt, answer = (_digest(part) for part in turn) if turn and complete else (None, None)
        warning = self._leak(whole, prompt, complete) or self._repetition(whole, prompt, answer)

        self._first.setdefault(whole, position)
        if complete:
            self._first_complete.setdefault(whole, position)
        if prompt is not None:
            answers = self._answers.setdefault(prompt, [])
            if len(answers) < 2 and all(answer != known for known, _ in answers):
                answers.append((answer, position))
        return warning

    def _leak(self, whole, prompt, complete):
        if self._evaluation is None or not complete:
            return None
        same = self._evaluation._first_complete.get(whole)
        if prompt in self._evaluation._answers:
            position = self._evaluation._answers[prompt][0][1]
            return "leak" if position == same else "leaked_prompt", position
        return ("leak", same) if same is not None else None

    def _repetition(self, whole, prompt, answer):
        if whole in self._first:
            return "duplicate", self._first[whole]
        for known, position in self._answers.get(prompt, []):
            if known != answer:
                return "conflict", position
        return None


def last_turn(example):
    """The tokens of the last answer and those before it, or None for an example trained on from its first token.

    example is encoded with its prompt masked. An EOS that closes the answer is a part of it, so an empty one is an answer too.
    """
    ids, labels = example["input_ids"], example["labels"]
    end = len(labels)
    while end > 0 and labels[end - 1] == _data.IGNORED:
        end -= 1
    start = end
    while start > 0 and labels[start - 1] != _data.IGNORED:
        start -= 1
    return (ids[:start], ids[start:end]) if 0 < start < end else None


def _digest(value):
    return hashlib.sha256(json.dumps(value).encode()).digest()
