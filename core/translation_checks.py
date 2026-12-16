"""Structural checks for translate, independent of the model's own warnings."""

from collections import Counter
import re

from core.entries import (
    TAG_TOKEN_RE, TranslationResult, prepare_plural_forms,
    check_slot, is_plural_entry,
)


# Match whole tokens before shorter alternatives such as Qt %1.
_CONVERSION = r"[-+#0']*(?:\d+|\*)?(?:\.(?:\d+|\*))?(?:hh|ll|[hlLztj])?[diuoxXfFeEgGaAcCsSpnr@]"
_TOKEN = re.compile(
    r"%%|%[A-Z][A-Z0-9_]+\b|%(?:\(\w+\)|\d+\$)" + _CONVERSION
    + r"|%L(?:n|\d+)|%\d+(?=[^\W\d_]{2,})"
    + r"|(?P<ordered>%" + _CONVERSION + r"|\{\s*(?::[^{}]*)?\})"
    + r"|%\d+|\$\d+|\$?\{\s*\$?[\w.-]+(?:![rsa])?(?:[:,][^{}]*|\s*)?\}"
)
_ESCAPE = re.compile(r"\\[nrt]|\r\n|[\n\r\t]|&(?:amp|lt|gt);")
_ENTITY_OR_AMP = re.compile(r"&(?:#\d+|#x[\da-fA-F]+|\w+);|&&")
_PROTECTED = re.compile(
    r"https?://[^\s<>]+|(?<!\w)--[\w-]+|\b[^\W_]+(?:_[^\W_]+){2,}\b|\b[^\W_]{3,}_[^\W_]{3,}\b"
)
_MARKER = re.compile(r"[&_](?=[^\W\d_])")
_ABBREV_AMP = re.compile(r"\b[A-Z]{1,3}&[A-Z]{1,3}\b")
# Treat English title-case pairs as conjunctions, keeping inline shortcuts like E&xit.
_WORD_JOINER = re.compile(r"(?i:(?<=\bdrag)&(?=drop\b))|(?<=[a-z]{2})&(?=[A-Z][a-z]{2,}\b)")
_STRFTIME = re.compile(r"(?<!%)%[YymHIMbBwWjzZVUklP](?![A-Za-z0-9_])")
_LINE_BREAK = re.compile(r"\\r\\n|\\[nr]|\r\n|[\r\n]")
_TAG_NAME = re.compile(r"^</?\s*([A-Za-z_][\w:.-]*)")
_INLINE_TAGS = frozenset({
    "a", "abbr", "b", "bdi", "bdo", "big", "cite", "code", "del", "dfn", "em",
    "font", "i", "ins", "kbd", "mark", "q", "s", "samp", "small", "span",
    "strike", "strong", "sub", "sup", "tt", "u", "var",
})


def _replace_markup_for_vocabulary(match: re.Match[str]) -> str:
    name_match = _TAG_NAME.match(match[0])
    if name_match and name_match[1].lower() in _INLINE_TAGS:
        return ""
    return " | "


def vocabulary_source(text: str) -> str:
    """Use boundaries so removing a token cannot create a new phrase."""
    # Remove inline formatting tags without breaking words (Sa<b>v</b>e -> Save),
    # while turning separating tags (<br>, <p>, etc.) and explicit line breaks into boundaries.
    text = TAG_TOKEN_RE.sub(_replace_markup_for_vocabulary, text)
    text = _LINE_BREAK.sub(" | ", text)
    text = _PROTECTED.sub(" | ", _TOKEN.sub(" | ", text))
    return _WORD_JOINER.sub(" and ", text)


def _markers(text: str) -> Counter:
    visible = _ENTITY_OR_AMP.sub(" ", _ESCAPE.sub(" ", _TOKEN.sub(" ", TAG_TOKEN_RE.sub("", text))))
    visible = re.sub(r"https?://\S+|__+", " ", visible)
    visible = _ABBREV_AMP.sub(" ", visible)
    visible = _WORD_JOINER.sub(" ", visible)
    return Counter(_MARKER.findall(visible))


def _edges(text: str) -> tuple[str, str]:
    return text[:len(text) - len(text.lstrip())], text[len(text.rstrip()):]


def form_issue(source: str, text: str) -> str | None:
    expected = list(_TOKEN.finditer(source))
    actual = list(_TOKEN.finditer(text))
    if Counter(m[0] for m in expected) != Counter(m[0] for m in actual):
        return "placeholder spelling or count"
    if not _STRFTIME.search(source):
        if [m[0] for m in expected if m.lastgroup] != [m[0] for m in actual if m.lastgroup]:
            return "positional placeholder order"
    if _edges(source) != _edges(text):
        return "leading or trailing whitespace"
    if Counter(_ESCAPE.findall(source)) != Counter(_ESCAPE.findall(text)):
        return "escapes, entities or line breaks"
    if ("&" in source or "_" in source) and _markers(source) != _markers(text):
        return "mnemonic markers"
    return None


def translation_issue(entry, result: TranslationResult) -> str | None:
    if is_plural_entry(entry):
        return prepare_plural_forms(entry, result, form_issue)[1]
    return check_slot((entry.msgid,), result.text, form_issue)[1]
