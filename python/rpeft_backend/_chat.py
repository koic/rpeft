def render(tokenizer, messages, add_generation_prompt=False):
    """Renders a chat transcript into the text the model was trained to see.

    add_generation_prompt marks where the assistant's turn begins. It belongs to
    inference only: training renders the transcript as written.
    """
    _check_roles(messages)
    messages = _without_control_tokens(tokenizer, messages)
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )

    # Tokenizers without a chat template (some base models) still need a deterministic rendering.
    # A template closes each reply with its own end marker; here the tokenizer's EOS does, when it has one,
    # so a model trained on this rendering can learn where a reply ends.
    eos = getattr(tokenizer, "eos_token", None) or ""
    rendered = "\n".join(
        "%s: %s%s" % (message["role"], message["content"], eos if message["role"] == "assistant" else "")
        for message in messages
    )
    if add_generation_prompt:
        rendered += "\nassistant:"

    return rendered


def segments(tokenizer, messages):
    """Splits a rendered transcript into (text, trainable) pairs, trainable for the assistant's turns.

    Each assistant turn is located by rendering the transcript up to its generation prompt and up to the
    end of the turn: the difference is what the model writes at inference, the turn's end marker included.
    """
    rendered = render(tokenizer, messages)
    pairs = []
    position = 0
    for index, message in enumerate(messages):
        # A turn opening the transcript answers nothing, such as a greeting, so it is read as context.
        # Locating it would also mean rendering an empty transcript, which chat templates refuse.
        if index == 0 or message.get("role") != "assistant":
            continue

        start = render(tokenizer, messages[:index], add_generation_prompt=True)
        through = render(tokenizer, messages[: index + 1])
        # Some templates render earlier turns differently once the conversation goes on, such as dropping
        # reasoning from past replies. The turn then cannot be located, and guessing would train on the wrong text.
        if not (rendered.startswith(through) and through.startswith(start) and len(start) >= position):
            raise ValueError(
                "the chat template renders earlier turns differently as the conversation goes on, so the "
                "assistant's replies cannot be located; pass train_on_prompt: true (--train-on-prompt in the CLI) "
                "to train on the whole transcript"
            )

        pairs.append((rendered[position : len(start)], False))
        pairs.append((rendered[len(start) : len(through)], True))
        position = len(through)

    pairs.append((rendered[position:], False))
    return [(text, trainable) for text, trainable in pairs if text]


def missing_end_of_turn(tokenizer, generation_config):
    """The special token an assistant turn ends with, when the model does not stop on it.

    An instruction-tuned model lists the chat template's end-of-turn token among its stop tokens. A base model
    does not, and may never have produced it, so a reply would run on past its end. Without a chat template the
    plain rendering ends a turn with the tokenizer's EOS, which a generation config may leave out too. None when
    the model stops on the token already, or when the turn ends with no special token.
    """
    token = _end_of_turn(tokenizer)
    if token is None or token in stop_token_ids(generation_config):
        return None
    return token


def eos_token_ids_with_end_of_turn(tokenizer, generation_config):
    """The generation config's EOS ids with the missing end-of-turn token added, or None when none is missing."""
    token = missing_end_of_turn(tokenizer, generation_config)
    if token is None:
        return None
    # First, as instruction-tuned Qwen models list theirs.
    return [token] + stop_token_ids(generation_config)


def stop_token_ids(generation_config):
    # Only the generation config counts: generate() stops on its EOS ids alone, not on the tokenizer's EOS.
    configured = getattr(generation_config, "eos_token_id", None)
    ids = list(configured) if isinstance(configured, (list, tuple)) else [configured]
    return [token for token in ids if token is not None]


# Some templates require a system turn and others refuse one, so the turn end is looked for with and without it.
PROBES = (
    [{"role": "user", "content": "RPEFT probe question"}],
    [{"role": "system", "content": "RPEFT probe system"}, {"role": "user", "content": "RPEFT probe question"}],
)
PROBE_REPLY = "RPEFT probe reply"


def _end_of_turn(tokenizer):
    for probe in PROBES:
        try:
            turns = segments(tokenizer, probe + [{"role": "assistant", "content": PROBE_REPLY}])
        except Exception:
            continue

        written = "".join(text for text, trainable in turns if trainable)
        if PROBE_REPLY not in written:
            return None

        after = written[written.index(PROBE_REPLY) + len(PROBE_REPLY) :].lstrip()
        ids = tokenizer.encode(after, add_special_tokens=False) if after else []
        if ids and tokenizer.convert_ids_to_tokens(ids[0]) in _control_tokens(tokenizer):
            return ids[0]
        return None

    # A template that refuses both probes leaves the turn end unknown, and RPEFT behaves as it would without one.
    return None


def chat_format(config):
    """Whether the model's tokenizer has a chat template, and the token that ends an assistant turn in it.

    Only the tokenizer is loaded: this serves a runtime such as Ollama, which renders the chat itself and needs
    to know where a reply ends.
    """
    from . import _models
    from ._errors import stage

    with stage("model_load"):
        tokenizer = _models.load_tokenizer(config["model"])
        token = _end_of_turn(tokenizer) if getattr(tokenizer, "chat_template", None) else None
        return {
            "chat_template": bool(getattr(tokenizer, "chat_template", None)),
            "end_of_turn": tokenizer.convert_ids_to_tokens(token) if token is not None else None,
        }


def writes_special_tokens(tokenizer):
    """Whether render's output already holds the special tokens, BOS included, that the model expects.

    A chat template writes them itself, so tokenizing its output must not add them again; the plain
    fallback rendering writes only the EOS closing each reply, so the rest, BOS included, are added.
    """
    return bool(getattr(tokenizer, "chat_template", None))


# Kept in step with RPEFT::Messages::ROLES. The Ruby side checks only the first line of a dataset file,
# so the rest of the file is checked here.
ROLES = ("system", "user", "assistant")


def _check_roles(messages):
    for message in messages:
        if message.get("role") not in ROLES:
            raise ValueError(
                "message role must be one of %s, got %r" % (", ".join(ROLES), message.get("role"))
            )


def trained_reply(tokenizer, messages, stop_ids):
    """The transcript's last reply as the model learns to write it, or None where it cannot be located.

    It is taken from the rendered transcript, after the generation prompt, as training takes it: some chat templates
    change a reply as they render it, such as dropping the reasoning before </think> or adding an empty block of it.
    The reply is then taken as_generated, and the whitespace the template puts around it is left out. A template that
    renders the earlier turns differently once the reply follows leaves the reply nowhere to be found, as training
    finds too unless it trains on the whole transcript.
    """
    start = render(tokenizer, messages[:-1], add_generation_prompt=True)
    through = render(tokenizer, messages)
    if not through.startswith(start):
        return None

    return as_generated(tokenizer, through[len(start):], stop_ids).strip()


def as_generated(tokenizer, text, stop_ids):
    """The text as a model trained to write it gets it back: cut where generation stops, at the first of stop_ids,
    and decoded as a generated answer is, without special tokens and with the clean-up the tokenizer applies."""
    from . import _models

    ids = _models.encode(tokenizer, text, add_special_tokens=False)
    end = next((index for index, token in enumerate(ids) if token in stop_ids), len(ids))
    return str(tokenizer.decode(ids[:end], skip_special_tokens=True))


def _without_control_tokens(tokenizer, messages):
    # The rendered text is tokenized as a whole, so a control token such as <|im_end|> written inside
    # a message would end the turn there and the rest would be read as a turn of its own. Message text
    # is data, so such tokens are removed from it; only the chat template may produce them.
    tokens = _control_tokens(tokenizer)
    if not tokens:
        return messages

    return [
        dict(message, content=_strip(message["content"], tokens))
        if isinstance(message.get("content"), str)
        else message
        for message in messages
    ]


def _control_tokens(tokenizer):
    tokens = set(getattr(tokenizer, "all_special_tokens", None) or [])
    for token in (getattr(tokenizer, "added_tokens_decoder", None) or {}).values():
        if getattr(token, "special", False):
            tokens.add(token.content)
    return sorted(tokens, key=len, reverse=True)


def _strip(content, tokens):
    # Repeated until stable, so removing one token cannot join its neighbors into another.
    while True:
        stripped = content
        for token in tokens:
            stripped = stripped.replace(token, "")
        if stripped == content:
            return stripped
        content = stripped
