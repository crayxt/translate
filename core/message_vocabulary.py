"""Local glossary matching shared by all model-backed localization tasks."""

from typing import Any

from core.term_extraction import (
    ScopedVocabularyEntry,
    build_relevant_vocabulary,
    build_scoped_vocabulary_entries,
)
from core.translation_checks import vocabulary_source

Vocabulary = list[ScopedVocabularyEntry] | str | None

VOCABULARY_HINTS = (
    "The optional top-level `relevant_vocabulary` list contains approved vocabulary/glossary candidates. "
    "For each message, use only terms that match its source and intended meaning. "
    "Choose among overlapping terms and senses using the message context, note, "
    "`part_of_speech` and `context_note`. "
    "Missing hints do not imply a term is wrong."
)


def match_message_vocabulary(message: dict[str, Any], entries: list[ScopedVocabularyEntry]) -> list[dict[str, str]]:
    """Match only the source. Never use existing translations or notes as lookup text."""
    if not entries:
        return []
    if "source_singular" in message or "source_plural" in message:
        source = " | ".join(message.get(key) or "" for key in ("source_singular", "source_plural"))
    else:
        source = message.get("source") or ""
    return build_relevant_vocabulary(vocabulary_source(source), entries)


def with_vocabulary(message: dict[str, Any], entries: list[ScopedVocabularyEntry]) -> dict[str, Any]:
    """Attach per-message `relevant_vocabulary` (cached for retries and single-entry reports)."""
    matches = match_message_vocabulary(message, entries)
    return {**message, "relevant_vocabulary": matches} if matches else message


def build_batch_vocabulary(
    messages: dict[str, dict[str, Any]],
    vocabulary: Vocabulary,
) -> list[dict[str, str]]:
    """Include each distinct sense once for the current request."""
    entries = build_scoped_vocabulary_entries(vocabulary) if isinstance(vocabulary, str) else vocabulary
    fields = ("source_term", "target_term", "part_of_speech", "context_note")
    grouped: dict[tuple[str, ...], dict[str, str]] = {}
    for message in messages.values():
        # Retryable tasks cache matches on the original messages.
        if entries is None:
            matches = message.get("relevant_vocabulary") or []
        else:
            matches = match_message_vocabulary(message, entries)
        for item in matches:
            key = tuple(item.get(field, "") for field in fields)
            if key not in grouped:
                grouped[key] = {field: item[field] for field in fields if field in item}

    return [grouped[key] for key in sorted(grouped, key=lambda parts: tuple(p.lower() for p in parts))]


def build_localization_payload(
    project_type: str,
    messages: dict[str, dict[str, Any]],
    source_lang: str,
    target_lang: str,
    *,
    vocabulary: Vocabulary = None,
    items_key: str = "messages",
    **task_fields: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "project_type": project_type,
        "source_lang": source_lang,
        "target_lang": target_lang,
        **task_fields,
    }
    batch_vocabulary = build_batch_vocabulary(messages, vocabulary)
    if batch_vocabulary:
        payload["relevant_vocabulary"] = batch_vocabulary
    # Keep the originals intact for retries, including non-contiguous IDs.
    payload[items_key] = {
        key: {k: v for k, v in message.items() if k != "relevant_vocabulary"}
        for key, message in messages.items()
    }
    return payload
