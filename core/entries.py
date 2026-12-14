from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Tuple

from core.task_issues import TaskIssue, normalize_task_issue

MAX_PROMPT_CONTEXT_CHARS = 180
MAX_PROMPT_NOTE_CHARS = 300
MAX_PROMPT_OCCURRENCES = 3

TRANSLATION_WARNING_CODES: Tuple[str, ...] = (
    "translate.ambiguous_term",
    "translate.unclear_source_meaning",
    "translate.glossary_variant_choice",
    "translate.possible_untranslated_token",
    "translate.placeholder_attention",
    "translate.length_or_ui_fit_risk",
)
DEFAULT_TRANSLATION_WARNING_CODE = "translate.unclear_source_meaning"
TranslationWarning = TaskIssue
PluralKey = int | str
TAG_TOKEN_RE = re.compile(r"</?[A-Za-z_][\w:.-]*(?:\s[^<>]*?)?/?>")
TAG_NAME_RE = re.compile(r"^</?\s*([A-Za-z_][\w:.-]*)")


@dataclass
class TranslationResult:
    text: str = ""
    plural_texts: List[str] = field(default_factory=list)
    warnings: List[TaskIssue] = field(default_factory=list)


def sanitize_model_text(text: str) -> str:
    """Drop NUL/control/surrogate/replacement chars from model output text."""
    if not isinstance(text, str) or not text:
        return text

    sanitized_chars: List[str] = []
    for char in text:
        codepoint = ord(char)
        # Keep horizontal tab, LF, and CR; drop all other ASCII control chars.
        if (0 <= codepoint <= 31 and char not in ("\t", "\n", "\r")) or codepoint == 127:
            continue
        # Drop Unicode surrogate code points and replacement char U+FFFD.
        if 0xD800 <= codepoint <= 0xDFFF or codepoint == 0xFFFD:
            continue
        sanitized_chars.append(char)
    return "".join(sanitized_chars)


def _extract_tag_tokens(text: str) -> List[str]:
    if not isinstance(text, str) or not text:
        return []
    return TAG_TOKEN_RE.findall(text)


def _extract_tag_name(tag_token: str) -> str:
    match = TAG_NAME_RE.match(tag_token.strip())
    return match.group(1) if match else ""


def _is_closing_tag(tag_token: str) -> bool:
    return tag_token.lstrip().startswith("</")


def _is_self_closing_tag(tag_token: str) -> bool:
    return tag_token.rstrip().endswith("/>")


def _collect_paired_tag_names(source_tokens: List[str]) -> set[str]:
    opening_counts: Counter[str] = Counter()
    closing_counts: Counter[str] = Counter()
    for token in source_tokens:
        name = _extract_tag_name(token)
        if not name or _is_self_closing_tag(token):
            continue
        if _is_closing_tag(token):
            closing_counts[name] += 1
        else:
            opening_counts[name] += 1
    return {
        name
        for name, opening_count in opening_counts.items()
        if opening_count > 0 and opening_count == closing_counts.get(name, 0)
    }


def _has_valid_tag_pairing(tokens: List[str], paired_names: set[str]) -> bool:
    stack: List[str] = []
    for token in tokens:
        name = _extract_tag_name(token)
        if not name or _is_self_closing_tag(token) or name not in paired_names:
            continue
        if _is_closing_tag(token):
            if not stack or stack[-1] != name:
                return False
            stack.pop()
        else:
            stack.append(name)
    return not stack


def tags_preserved(source_text: str, candidate_text: str) -> bool:
    source_tokens = _extract_tag_tokens(source_text)
    candidate_tokens = _extract_tag_tokens(candidate_text)
    if Counter(source_tokens) != Counter(candidate_tokens):
        return False
    paired_names = _collect_paired_tag_names(source_tokens)
    return _has_valid_tag_pairing(candidate_tokens, paired_names)


def json_load_maybe(text: str) -> Any:
    payload = text.strip()
    if not payload:
        return None
    if payload.startswith("```"):
        lines = payload.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            payload = "\n".join(lines[1:-1]).strip()
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def decode_model_response(response: Any) -> Any:
    """Unwrap native provider responses or decode plain and fenced JSON."""
    if not isinstance(response, (dict, list, str)):
        parsed = getattr(response, "parsed", None)
        response = parsed if parsed is not None else getattr(response, "text", None)
    return json_load_maybe(response) if isinstance(response, str) else response


def response_rows(payload: Any, field: str) -> Iterator[dict[str, Any]]:
    rows = payload.get(field) if isinstance(payload, dict) else None
    if isinstance(rows, list):
        yield from (row for row in rows if isinstance(row, dict))


def indexed_response_rows(payload: Any, field: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """Omit every occurrence of ambiguous IDs so selective retries can recover them."""
    rows: dict[str, dict[str, Any] | None] = {}
    for row in response_rows(payload, field):
        key = row.get("id")
        if type(key) in (str, int) and (item_id := str(key).strip()):
            rows[item_id] = None if item_id in rows else row
    for item_id, row in rows.items():
        if row is not None:
            yield item_id, row


def model_text_fields(item: dict[str, Any]) -> tuple[str, list[str]] | None:
    """Allow omitted or nullable fields, but never stringify malformed model data."""
    text = item.get("text")
    forms = item.get("plural_texts")
    if text is None:
        text = ""
    if forms is None:
        forms = []
    if not isinstance(text, str) or not isinstance(forms, list):
        return None
    # Reject the entire row instead of shifting later slots or triggering text fallback.
    if any(not isinstance(form, str) for form in forms):
        return None
    return sanitize_model_text(text), [sanitize_model_text(form) for form in forms]


def _normalize_translation_payload(payload: Any) -> Dict[str, TranslationResult]:
    results: Dict[str, TranslationResult] = {}
    if isinstance(payload, dict):
        if "translations" in payload:
            for msg_id, item in indexed_response_rows(payload, "translations"):
                fields = model_text_fields(item)
                if fields is None:
                    continue
                text, plural_texts = fields
                warnings_raw = item.get("warnings")
                warnings: List[TaskIssue] = []
                if isinstance(warnings_raw, list):
                    for value in warnings_raw:
                        normalized_warning = normalize_translation_warning(value)
                        if normalized_warning is not None:
                            warnings.append(normalized_warning)
                results[str(msg_id)] = TranslationResult(
                    text=text,
                    plural_texts=plural_texts,
                    warnings=warnings,
                )
            return results
        for key, value in payload.items():
            if isinstance(value, str):
                results[str(key)] = TranslationResult(text=sanitize_model_text(value))
            elif isinstance(value, dict):
                text = value.get("text")
                if isinstance(text, str):
                    text = sanitize_model_text(text)
                    warnings_raw = value.get("warnings")
                    warnings: List[TaskIssue] = []
                    if isinstance(warnings_raw, list):
                        for warning_value in warnings_raw:
                            normalized_warning = normalize_translation_warning(warning_value)
                            if normalized_warning is not None:
                                warnings.append(normalized_warning)
                    results[str(key)] = TranslationResult(text=text, warnings=warnings)
    return results


def normalize_translation_warning(value: Any) -> TaskIssue | None:
    return normalize_task_issue(
        value,
        allowed_codes=TRANSLATION_WARNING_CODES,
        default_code=DEFAULT_TRANSLATION_WARNING_CODE,
        allowed_severities=("warning", "info"),
        default_severity="warning",
        default_origin="model",
    )


def parse_response(response_payload: Any) -> Dict[str, TranslationResult]:
    return _normalize_translation_payload(decode_model_response(response_payload))


def is_non_empty_text(value: str | None) -> bool:
    return isinstance(value, str) and bool(value.strip())


def normalize_model_escaped_text(source_text: str, candidate_text: str) -> str:
    if not isinstance(candidate_text, str):
        return candidate_text

    normalized = sanitize_model_text(candidate_text)
    replacements = (
        ("\n", "\\n"),
        ("\t", "\\t"),
        ("\r", "\\r"),
        ("\a", "\\a"),
        ("\b", "\\b"),
        ("\f", "\\f"),
        ("\v", "\\v"),
    )
    for actual_char, escaped_seq in replacements:
        source_uses_actual = actual_char in source_text and escaped_seq not in source_text
        candidate_uses_literal = escaped_seq in normalized and actual_char not in normalized
        if source_uses_actual and candidate_uses_literal:
            normalized = normalized.replace(escaped_seq, actual_char)

        source_uses_literal = escaped_seq in source_text and actual_char not in source_text
        candidate_uses_actual = actual_char in normalized and escaped_seq not in normalized
        if source_uses_literal and candidate_uses_actual:
            normalized = normalized.replace(actual_char, escaped_seq)

    source_uses_quote = '"' in source_text and '\\"' not in source_text
    candidate_uses_escaped_quote = '\\"' in normalized and '"' not in normalized
    if source_uses_quote and candidate_uses_escaped_quote:
        normalized = normalized.replace('\\"', '"')
    return normalized


def is_plural_entry(entry: Any) -> bool:
    return bool(getattr(entry, "msgid_plural", None))


def get_plural_form_count(entry: Any) -> int:
    if not is_plural_entry(entry):
        return 0
    plural_map = getattr(entry, "msgstr_plural", None)
    if isinstance(plural_map, dict) and plural_map:
        return len(plural_map)
    return 2


def get_plural_slot_ids(entry: Any) -> List[str]:
    if not is_plural_entry(entry):
        return []
    plural_map = getattr(entry, "msgstr_plural", None)
    if isinstance(plural_map, dict) and plural_map:
        plural_keys = sorted(plural_map.keys(), key=plural_key_sort_key)
        return [str(key) for key in plural_keys]
    return [str(index) for index in range(get_plural_form_count(entry))]


def translation_has_content(result: TranslationResult | None) -> bool:
    if result is None:
        return False
    if is_non_empty_text(result.text):
        return True
    return any(is_non_empty_text(text) for text in result.plural_texts)


def plural_key_sort_key(key: object) -> Tuple[int, int | str]:
    try:
        return 0, int(key)
    except (TypeError, ValueError):
        return 1, str(key)


def build_entry_source_text(entry: Any) -> str:
    if is_plural_entry(entry):
        return f"Singular: {entry.msgid}\nPlural: {entry.msgid_plural}"
    return entry.msgid


def plural_sources_for_slot(entry: Any, key: PluralKey, count: int) -> tuple[str, ...]:
    """Choose the same source patterns for translation, QA and revision."""
    named_sources = getattr(entry, "plural_sources", {})
    if key in named_sources:
        return (named_sources[key],)
    if str(key) == "0" and count > 1:
        # Some locales use the counted form even in the first slot.
        return (entry.msgid, entry.msgid_plural)
    # A single numeric slot must cover every count.
    return (entry.msgid_plural,)



def check_slot(
    sources: tuple[str, ...],
    text: str,
    check_form: Callable[[str, str], str | None] | None = None,
    *,
    normalize: bool = True,
) -> tuple[str, str | None]:
    """Accept a form only when one source matches both its tags and its placeholders."""
    issue = "tags"
    for source in sources:
        candidate = normalize_model_escaped_text(source, text) if normalize else text
        if tags_preserved(source, candidate):
            issue = check_form(source, candidate) if check_form else None
            if issue is None:
                return candidate, None
    return text, issue


def prepare_plural_forms(
    entry: Any,
    result: TranslationResult,
    check_form: Callable[[str, str], str | None] | None = None,
) -> tuple[dict[PluralKey, str], str | None]:
    """Validate every slot against one complete source before changing any slot."""
    keys = sorted(entry.msgstr_plural, key=plural_key_sort_key) or list(range(get_plural_form_count(entry)))
    forms = result.plural_texts
    if not any(is_non_empty_text(text) for text in forms):
        text = result.text
        if not is_non_empty_text(text) or ("singular:" in text.lower() and "plural:" in text.lower()):
            return {}, "plural slot alignment"
        forms = [text] * len(keys)
    elif len(forms) == 1 and entry.msgid == entry.msgid_plural:
        # Qt numerus entries have a single source pattern.
        forms = forms * len(keys)
    if len(forms) != len(keys) or not all(is_non_empty_text(text) for text in forms):
        return {}, "plural slot alignment"

    prepared = {}
    for key, text in zip(keys, forms):
        sources = plural_sources_for_slot(entry, key, len(keys))
        candidate, issue = check_slot(sources, text, check_form)
        if issue:
            return {}, issue
        prepared[key] = candidate
    return prepared, None


def translation_result_has_tag_mismatch(entry: Any, result: TranslationResult) -> bool:
    if is_plural_entry(entry):
        return prepare_plural_forms(entry, result)[1] == "tags"
    source = build_entry_source_text(entry)
    return bool(result.text) and not tags_preserved(source, normalize_model_escaped_text(source, result.text))


def apply_translation_to_entry(
    entry: Any,
    result: TranslationResult,
    *,
    check_form: Callable[[str, str], str | None] | None = None,
) -> bool:
    if is_plural_entry(entry):
        plural_map = getattr(entry, "msgstr_plural", None)
        if not isinstance(plural_map, dict):
            return False
        prepared, issue = prepare_plural_forms(entry, result, check_form)
        if issue:
            return False
        for key, text in prepared.items():
            plural_map[key] = text
        if hasattr(entry, "mark_translated"):
            entry.mark_translated()
        return True

    source_text = build_entry_source_text(entry)
    if not result.text:
        return False
    normalized_text, issue = check_slot((source_text,), result.text, check_form)
    if issue:
        return False
    entry.msgstr = normalized_text
    if hasattr(entry, "mark_translated"):
        entry.mark_translated()
    return True


def _normalize_prompt_hint(text: str, max_chars: int) -> str:
    compact = " ".join(text.split())
    if not compact:
        return ""
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def get_entry_prompt_context_and_note(entry: Any) -> Tuple[str | None, str | None]:
    context_parts: List[str] = []
    note_parts: List[str] = []

    def add_unique(items: List[str], value: str | None) -> None:
        if value is None:
            return
        cleaned = " ".join(str(value).split())
        if cleaned and cleaned not in items:
            items.append(cleaned)

    add_unique(context_parts, getattr(entry, "msgctxt", None))
    add_unique(context_parts, getattr(entry, "prompt_context", None))
    add_unique(note_parts, getattr(entry, "prompt_note", None))
    add_unique(note_parts, getattr(entry, "tcomment", None))
    add_unique(note_parts, getattr(entry, "comment", None))

    occurrences = getattr(entry, "occurrences", None)
    if isinstance(occurrences, list) and occurrences:
        formatted: List[str] = []
        for occurrence in occurrences[:MAX_PROMPT_OCCURRENCES]:
            if not isinstance(occurrence, tuple) or not occurrence:
                continue
            file_part = str(occurrence[0]).strip() if occurrence[0] is not None else ""
            if not file_part:
                continue
            line_part = ""
            if len(occurrence) > 1 and occurrence[1] is not None and str(occurrence[1]).strip():
                line_part = str(occurrence[1]).strip()
            formatted.append(f"{file_part}:{line_part}" if line_part else file_part)
        if formatted:
            add_unique(note_parts, f"locations: {', '.join(formatted)}")

    context = _normalize_prompt_hint(" | ".join(context_parts), MAX_PROMPT_CONTEXT_CHARS)
    note = _normalize_prompt_hint(" | ".join(note_parts), MAX_PROMPT_NOTE_CHARS)
    return (context or None), (note or None)


def build_source_message_payload(entry: Any) -> Dict[str, Any]:
    payload: Dict[str, Any]
    if is_plural_entry(entry):
        payload = {
            "source_singular": entry.msgid,
            "source_plural": entry.msgid_plural,
            "plural_forms": get_plural_form_count(entry),
            "plural_slots": get_plural_slot_ids(entry),
        }
    else:
        payload = {"source": build_entry_source_text(entry)}
    context, note = get_entry_prompt_context_and_note(entry)
    if context:
        payload["context"] = context
    if note:
        payload["note"] = note
    return payload


def build_prompt_message_payload(entry: Any) -> Dict[str, Any]:
    payload = build_source_message_payload(entry)
    if is_plural_entry(entry):
        plural_forms = int(payload.get("plural_forms", 0) or 0)
        note = str(payload.get("note", "") or "")
        plural_note = (
            f"plural forms required: {plural_forms}"
            " | translate source_singular and source_plural separately but keep them"
            " terminologically and stylistically consistent"
            " | for target languages with no plural difference (for example Kazakh),"
            " repeat the consistent wording in all required plural slots"
        )
        if payload["plural_slots"] == ["0"]:
            plural_note = (
                "plural forms required: 1 | use source_plural for the single slot covering all counts,"
                " retaining its count placeholders and markup"
            )
        note = f"{note} | {plural_note}" if note else plural_note
        payload["note"] = note
    return payload


__all__ = [
    "PluralKey",
    "TranslationResult",
    "apply_translation_to_entry",
    "build_entry_source_text",
    "build_source_message_payload",
    "build_prompt_message_payload",
    "get_entry_prompt_context_and_note",
    "get_plural_form_count",
    "get_plural_slot_ids",
    "is_non_empty_text",
    "is_plural_entry",
    "decode_model_response",
    "indexed_response_rows",
    "model_text_fields",
    "response_rows",
    "json_load_maybe",
    "normalize_model_escaped_text",
    "parse_response",
    "plural_key_sort_key",
    "prepare_plural_forms",
    "plural_sources_for_slot",
    "check_slot",
    "translation_result_has_tag_mismatch",
    "translation_has_content",
]
