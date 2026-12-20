"""Gives a completion to the caller piece by piece while it is generated.

A stopping criterion does it, as Transformers calls one after every step of every way of decoding, and it alone can
end a generation. Transformers' TextStreamer decodes anew after each line break, which loses leading spaces with some
tokenizers, and holds text without spaces, such as Japanese, back until the end.
"""

import copy
import json
import re

from ._errors import BackendError

STOP = "stop"
BYTE_TOKEN = re.compile(r"<0x[0-9A-Fa-f]{2}>")


def pieces(tokenizer, model, prompt_length, cut, options, on_text):
    """A stopping criterion that calls on_text with a JSON string per step, its text empty when there is none to give.

    cut shortens the ids generated so far as it does those of the final answer. finish, called with the final text,
    gives what is left of it, so that the pieces joined are the completion.
    """
    from transformers import StoppingCriteria

    decoder = _appending_decoder(tokenizer) if _appends_to_one_sequence(model, options) else None

    class Pieces(StoppingCriteria):
        sent = ""
        stopped = False

        def __call__(self, input_ids, scores, **kwargs):
            import torch

            # Called without text too: Ruby raises a pending Ctrl-C only once it is running.
            self._send(decoder(cut(input_ids[0][prompt_length:].tolist())) if decoder else self.sent)
            return torch.full((input_ids.shape[0],), self.stopped, dtype=torch.bool, device=input_ids.device)

        def finish(self, text):
            if not self.stopped and text != self.sent:
                self._send(text)

        def _send(self, text):
            if not text.startswith(self.sent):
                raise BackendError("generation", "the tokenizer changed text that was already given to the block")
            piece = text[len(self.sent):]
            self.sent = text
            if on_text(json.dumps({"text": piece})) == STOP:
                self.stopped = True

    return Pieces()


def _appends_to_one_sequence(model, options):
    # Beam search settles on a sequence at its end only, and assisted generation shows candidates it may reject.
    from transformers.generation.configuration_utils import GenerationMode

    config = copy.deepcopy(model.generation_config)
    config.update(**options)
    return config.get_generation_mode() in (GenerationMode.GREEDY_SEARCH, GenerationMode.SAMPLE)


def _appending_decoder(tokenizer):
    """Decodes ids into the text that no later id can change, or None for a tokenizer not known to only append."""
    kind = _decoder_kind(tokenizer)
    if kind is None or _cleans_up(tokenizer):
        return None
    special = {index for index, token in tokenizer.added_tokens_decoder.items() if token.special}

    def decode(ids):
        if kind == "byte_fallback":
            # While any part of a run of byte tokens is incomplete, the whole run decodes to U+FFFD, characters
            # that were complete included. Decoding skips special tokens, and the ids a model may have beyond its
            # tokenizer's vocabulary, so neither ends a run.
            end = len(ids)
            while end > 0 and (ids[end - 1] in special or _is_byte_or_unknown(tokenizer, ids[end - 1])):
                end -= 1
            return str(tokenizer.decode(ids[:end], skip_special_tokens=True))
        # A character whose bytes are not complete yet.
        return str(tokenizer.decode(ids, skip_special_tokens=True)).rstrip("\ufffd")

    return decode


def _is_byte_or_unknown(tokenizer, index):
    token = tokenizer.convert_ids_to_tokens(index)
    return token is None or BYTE_TOKEN.fullmatch(token) is not None


def _decoder_kind(tokenizer):
    if not getattr(tokenizer, "is_fast", False) or tokenizer.backend_tokenizer.decoder is None:
        return None

    decoder = json.loads(tokenizer.backend_tokenizer.decoder.__getstate__())
    if decoder["type"] in ("ByteLevel", "Metaspace"):
        return "plain"
    if decoder["type"] != "Sequence":
        return None

    # The decoders of the Llama and Gemma families.
    steps = decoder["decoders"]
    if [step["type"] for step in steps] not in (["Replace", "ByteFallback", "Fuse"], ["Replace", "ByteFallback", "Fuse", "Strip"]):
        return None
    if steps[0]["pattern"] != {"String": "\u2581"} or steps[0]["content"] != " ":
        return None
    return "byte_fallback" if len(steps) == 3 or steps[3]["stop"] == 0 else None


def _cleans_up(tokenizer):
    # Clean-up of tokenization spaces turns " ." into ".", so a space already given would have to be taken back.
    # Asking for it has no effect with some tokenizers, so the effect is what is looked for.
    ids = tokenizer(" . ' . n't", add_special_tokens=False)["input_ids"]
    return tokenizer.decode(ids) != tokenizer.decode(ids, clean_up_tokenization_spaces=False)
