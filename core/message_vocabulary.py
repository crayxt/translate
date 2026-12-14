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
    "Each item may include `relevant_vocabulary`, a list of approved vocabulary/glossary "
    "candidates matched to its source. Use the message context, note, part_of_speech and "
    "context_note to choose the applicable sense. Ignore unrelated matches. "
    "An absent hint does not imply a term is incorrect."
)


def with_vocabulary(message: dict[str, Any], entries: list[ScopedVocabularyEntry]) -> dict[str, Any]:
    """Match only the source. Never use existing translations or notes as lookup text."""
    if not entries:
        return message
    if "source_singular" in message or "source_plural" in message:
        source = " | ".join(message.get(key) or "" for key in ("source_singular", "source_plural"))
    else:
        source = message.get("source") or ""
    matches = build_relevant_vocabulary(vocabulary_source(source), entries)
    return {**message, "relevant_vocabulary": matches} if matches else message


def scope_messages(messages: dict[str, dict[str, Any]], vocabulary: Vocabulary) -> dict[str, dict[str, Any]]:
    """CLI runs pass precompiled entries. Standalone prompt builders also accept glossary text."""
    if not vocabulary:
        return messages
    entries = build_scoped_vocabulary_entries(vocabulary) if isinstance(vocabulary, str) else vocabulary
    return {key: with_vocabulary(message, entries) for key, message in messages.items()}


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
    return {
        "project_type": project_type,
        "source_lang": source_lang,
        "target_lang": target_lang,
        **task_fields,
        items_key: scope_messages(messages, vocabulary),
    }
