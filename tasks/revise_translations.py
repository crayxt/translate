#!/usr/bin/env python3

from __future__ import annotations

import argparse
import asyncio
import os
from dataclasses import dataclass, field
from functools import partial
from tempfile import TemporaryDirectory
from typing import Any, Callable, Dict, List, Tuple

from core.cli_errors import CliError
from core.review_common import (
    build_target_script_guidance as build_shared_target_script_guidance,
    has_reviewable_translation as has_shared_reviewable_translation,
    get_translation_plural_forms as get_plural_texts,
    limit_items,
    normalize_limits as normalize_review_limits,
)
from core.formats import (
    EntryStatus,
    FileKind,
    SaveFile,
    UnifiedEntry,
    build_entry_source_text,
    detect_file_kind,
    get_entry_prompt_context_and_note,
    load_paired_android_xml,
    load_paired_txt,
    load_po,
    load_resx,
    load_single_file,
    load_strings,
    load_ts,
    load_xliff,
    pair_entries_by_context_or_index,
)
from core.entries import (
    decode_model_response, indexed_response_rows, model_text_fields,
    TranslationResult, build_source_message_payload, check_slot, get_plural_form_count, prepare_plural_forms,
)
from core.translation_checks import form_issue
from core.providers import DEFAULT_PROVIDER, DEFAULT_PROVIDER_NAME, TranslationProvider
from core.message_vocabulary import VOCABULARY_HINTS, build_localization_payload, Vocabulary
from core.term_extraction import build_scoped_vocabulary_entries
from core.request_contents import TaskRequestSpec, build_task_request_contents
from core.task_cli import (
    add_glossary_argument,
    add_language_arguments,
    add_max_attempts_argument,
    add_probe_argument,
    add_provider_arguments,
    add_rules_arguments,
    add_runtime_limit_arguments,
    build_task_parser,
    resolve_provider_model,
    run_task_main,
)
from core.runtime import DEFAULT_BATCH_SIZE, DEFAULT_PARALLEL_REQUESTS
from core.system_instructions import (
    SHARED_GLOSSARY_SENSE_RULES,
    SHARED_LOCALIZATION_INVARIANTS,
    build_priority_order_section,
    join_instruction_sections,
    render_instruction_section,
)
from core.task_batches import Messages, build_fixed_batches, retry_missing, run_model_batches
from core.task_runtime import (
    build_provider_generation_config,
    build_task_runtime_context,
    configure_utf8_stdio,
    model_configuration,
    print_startup_configuration,
)
from core.task_issues import (
    TaskIssue,
    build_task_issue_schema,
    normalize_task_issue,
)


DEFAULT_REVISION_BATCH_SIZE = DEFAULT_BATCH_SIZE
DEFAULT_REVISION_PARALLEL = DEFAULT_PARALLEL_REQUESTS

REVISION_SYSTEM_INSTRUCTION = join_instruction_sections(
    "You are revising existing software localization translations.",
    render_instruction_section(
        "REVISION REQUIREMENTS",
        "Review each item against the source text, current translation, and user instruction",
        "Keep the current translation unchanged when it already satisfies the instruction",
        "Change only entries where the instruction clearly applies and the current translation needs an update",
        "If the instruction is ambiguous or not clearly applicable to a specific item, keep that item unchanged",
        "Never return an empty updated translation",
        "Do not rewrite unrelated wording just because a different phrasing is possible",
        "Do not translate or rewrite context/note metadata",
    ),
    build_priority_order_section(include_user_instruction=True),
    SHARED_LOCALIZATION_INVARIANTS,
    SHARED_GLOSSARY_SENSE_RULES,
)

REVISION_ISSUE_CODES: tuple[str, ...] = (
    "revise.instruction_ambiguous",
    "revise.source_unclear",
    "revise.glossary_variant_choice",
    "revise.placeholder_attention",
    "revise.length_or_ui_fit_risk",
    "revise.other",
)

REVISION_ISSUE_CODE_GUIDANCE: Dict[str, str] = {
    "revise.instruction_ambiguous": "the instruction is ambiguous for this item",
    "revise.source_unclear": "the source meaning is unclear or underspecified",
    "revise.glossary_variant_choice": "multiple approved glossary variants existed and one was chosen",
    "revise.placeholder_attention": "placeholders or protected tokens required extra care",
    "revise.length_or_ui_fit_risk": "the revised text may be risky for UI fit or length",
    "revise.other": "there is another review-worthy concern that does not fit a more specific code",
}


REVISION_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "revisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "action": {"type": "string"},
                    "text": {"type": "string"},
                    "plural_texts": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "reason": {"type": "string"},
                    "issues": {
                        "type": "array",
                        "items": build_task_issue_schema(
                            REVISION_ISSUE_CODES,
                            allowed_severities=("warning", "info"),
                        ),
                    },
                },
                "required": ["id", "action"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["revisions"],
    "additionalProperties": False,
}


@dataclass(slots=True)
class RevisionResult:
    """Normalized model output for one reviewed translation item."""
    action: str
    text: str = ""
    plural_texts: List[str] = field(default_factory=list)
    reason: str = ""
    issues: List[TaskIssue] = field(default_factory=list)


@dataclass(slots=True)
class ReviewItem:
    """Revision-ready view of one translated entry plus its review context."""
    entry: UnifiedEntry
    source_text: str
    current_text: str
    current_plural_texts: List[str]
    plural_form_count: int
    context: str = ""
    note: str = ""
    pair_key: str = ""


@dataclass(slots=True)
class ReviewBundle:
    """Loaded file state and review items for one revision run."""
    file_kind: FileKind
    entries: List[UnifiedEntry]
    write_file: Callable[[str], None]
    generated_output_path: str
    items: List[ReviewItem]
    warnings: List[str] = field(default_factory=list)

    def save_callback(self, destination: str | None = None) -> None:
        """Replace only the requested revision file, after serialization succeeds."""
        target = os.path.abspath(destination or self.generated_output_path)
        with TemporaryDirectory(dir=os.path.dirname(target)) as staging:
            temporary = os.path.join(staging, os.path.basename(target))
            self.write_file(temporary)
            os.replace(temporary, target)


def build_revision_generation_config(
    thinking_level: str | None = None,
    *,
    provider: TranslationProvider = DEFAULT_PROVIDER,
    system_instruction: str | None = None,
    project_rules: str | None = None,
    flex_mode: bool = False,
    seed: int | None = None,
) -> Any:
    """Build the provider generation config for revision batches."""
    return build_provider_generation_config(
        provider=provider,
        thinking_level=thinking_level,
        json_schema=REVISION_RESPONSE_SCHEMA,
        system_instruction=REVISION_SYSTEM_INSTRUCTION if system_instruction is None else system_instruction,
        project_rules=project_rules,
        flex_mode=flex_mode,
        seed=seed,
    )


configure_stdio = configure_utf8_stdio


def build_revision_output_path(file_path: str) -> str:
    """Build the default output path for a revised file."""
    root, ext = os.path.splitext(file_path)
    return f"{root}-revised{ext}"


def normalize_limits(
    total_items: int,
    batch_size_arg: int | None,
    parallel_arg: int | None,
) -> Tuple[int, int, str]:
    """Resolve revision batch limits, applying task defaults when omitted."""
    return normalize_review_limits(
        total_items=total_items,
        batch_size_arg=batch_size_arg,
        parallel_arg=parallel_arg,
        default_batch_size=DEFAULT_REVISION_BATCH_SIZE,
        default_parallel=DEFAULT_REVISION_PARALLEL,
        label="revision",
    )


def _clean(text: str | None) -> str:
    """Trim a possibly missing string value."""
    return str(text or "").strip()


def _normalize_revision_payload(payload: Any) -> Dict[str, RevisionResult]:
    """Normalize raw revision JSON into typed per-item results."""
    results: Dict[str, RevisionResult] = {}
    for msg_id, item in indexed_response_rows(payload, "revisions"):
        action = _clean(item.get("action")).lower()
        fields = model_text_fields(item)
        if action not in ("keep", "update") or fields is None:
            continue
        text, plural_texts = fields
        if action == "update" and not text.strip() and not any(form.strip() for form in plural_texts):
            continue
        reason = str(item["reason"]) if item.get("reason") is not None else ""

        issues: List[TaskIssue] = []
        issues_raw = item.get("issues")
        if isinstance(issues_raw, list):
            for value in issues_raw:
                issue = normalize_task_issue(
                    value,
                    allowed_codes=REVISION_ISSUE_CODES,
                    default_code="revise.other",
                    allowed_severities=("warning", "info"),
                    default_severity="warning",
                    default_origin="model",
                )
                if issue is not None:
                    issues.append(issue)

        results[str(msg_id)] = RevisionResult(
            action=action,
            text=text,
            plural_texts=plural_texts,
            reason=reason,
            issues=issues,
        )

    return results


def parse_revision_response(response_payload: Any) -> Dict[str, RevisionResult]:
    """Parse provider output into revision results keyed by item id."""
    return _normalize_revision_payload(decode_model_response(response_payload))


def has_reviewable_translation(entry: UnifiedEntry) -> bool:
    """Return whether an entry has translated content worth revising."""
    return has_shared_reviewable_translation(
        entry,
        plural_texts=get_plural_texts(entry),
        allow_context_only=True,
    )


def limit_review_items(items: List[ReviewItem], num_messages: int | None) -> List[ReviewItem]:
    """Apply an optional prefix limit to the revision item list."""
    return limit_items(items, num_messages)


def build_target_script_guidance(target_lang: str) -> str | None:
    """Return target-script guidance for revised translations."""
    return build_shared_target_script_guidance(
        target_lang,
        update_wording=lambda: "updated target text",
    )


def build_revision_system_instruction(target_lang: str) -> str:
    """Build the final revision system instruction for the selected language."""
    parts = [REVISION_SYSTEM_INSTRUCTION.strip()]
    script_guidance = build_target_script_guidance(target_lang)
    if script_guidance:
        parts.append(render_instruction_section("TARGET SCRIPT", script_guidance))
    return "\n\n".join(parts)


def build_revision_request_spec() -> TaskRequestSpec:
    """Describe the structured contract for revision batches."""
    return TaskRequestSpec(
        task_intro="Revise each software localization translation item.",
        task_lines=(
            "Review each item against the source text, current translation, and user instruction.",
        ),
        payload_lines=(
            VOCABULARY_HINTS,
            "Plural items include `source_singular`, `source_plural`, `plural_slots`, and `current_plural_texts` in slot order.",
            "The payload contains the user instruction, source language, target language, and an `items` map.",
        ),
        output_lines=(
            "Return only valid JSON, with no markdown or commentary.",
            "Return one result for every input item id.",
            "Keep each result `id` exactly the same as the input key.",
            "Use action `keep` when no change is needed.",
            "Use action `update` only when the current translation should change to satisfy the instruction.",
            "If action is `update`, provide the full corrected target text.",
            "For plural items, if action is `update`, provide exactly `item.plural_forms` plural_texts.",
            "If the target language effectively uses one plural wording, repeat it in all required plural slots.",
            "Keep `reason` short and concrete.",
            "Use `issues` only when an item has a real ambiguity or another review-worthy concern.",
            "Each issue must be an object with `code`, `message`, and `severity`.",
            f"Allowed issue codes: {', '.join(REVISION_ISSUE_CODES)}.",
            *tuple(
                f"Use `{code}` when {description}."
                for code, description in REVISION_ISSUE_CODE_GUIDANCE.items()
            ),
            "Use severity `warning` for real revision risk and `info` for notable but non-blocking decisions.",
        ),
    )


def build_revision_request_payload(
    messages: Dict[str, Dict[str, Any]],
    source_lang: str,
    target_lang: str,
    instruction: str,
    vocabulary: Vocabulary,
    translation_rules: str | None = None,
) -> dict[str, Any]:
    """Build the structured payload for a revision batch."""
    extra_fields: Dict[str, Any] = {"instruction": instruction}
    if translation_rules and str(translation_rules).strip():
        extra_fields["translation_rules"] = translation_rules
    return build_localization_payload(
        "software_ui_revision", messages, source_lang, target_lang,
        vocabulary=vocabulary,
        items_key="items",
        **extra_fields,
    )


def build_revision_request_contents(
    messages: Dict[str, Dict[str, Any]],
    source_lang: str,
    target_lang: str,
    instruction: str,
    vocabulary: Vocabulary,
    translation_rules: str | None = None,
    *,
    provider: TranslationProvider | None = DEFAULT_PROVIDER,
) -> Any:
    """Build provider-native request contents for a revision batch."""
    return build_task_request_contents(
        provider=provider,
        task_spec=build_revision_request_spec(),
        function_name="translation_revision_batch",
        payload=build_revision_request_payload(
            messages=messages,
            source_lang=source_lang,
            target_lang=target_lang,
            instruction=instruction,
            vocabulary=vocabulary,
            translation_rules=translation_rules,
        ),
    )


def build_revision_prompt(
    messages: Dict[str, Dict[str, Any]],
    source_lang: str,
    target_lang: str,
    instruction: str,
    vocabulary: Vocabulary,
    translation_rules: str | None = None,
) -> str:
    """Render the plain-text fallback prompt for one revision batch."""
    return build_revision_request_contents(
        messages, source_lang, target_lang,
        instruction=instruction,
        vocabulary=vocabulary,
        translation_rules=translation_rules,
        provider=None,
    )


def build_review_message_payload(item: ReviewItem) -> Dict[str, Any]:
    """Build one revision payload item from a prepared review record."""
    payload = build_source_message_payload(item.entry) if item.plural_form_count else {"source": item.source_text}
    payload["current_translation"] = item.current_text
    if item.current_plural_texts:
        payload["current_plural_texts"] = item.current_plural_texts
    if item.context:
        payload["context"] = item.context
    if item.note:
        payload["note"] = item.note
    return payload


def _join_non_empty(parts: List[str]) -> str:
    """Join unique non-empty note fragments with a stable separator."""
    seen: set[str] = set()
    result: List[str] = []
    for value in parts:
        cleaned = _clean(value)
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
    return " | ".join(result)


def build_review_item(entry: UnifiedEntry) -> ReviewItem:
    """Project a translated entry into the normalized revision item shape."""
    context, note = get_entry_prompt_context_and_note(entry)
    current_plural_texts = get_plural_texts(entry)
    current_text = current_plural_texts[0] if current_plural_texts else str(entry.msgstr or "")
    pair_key = _clean(context) or _clean(entry.msgctxt) or _clean(entry.msgid)
    return ReviewItem(
        entry=entry,
        source_text=build_entry_source_text(entry),
        current_text=current_text,
        current_plural_texts=current_plural_texts,
        plural_form_count=get_plural_form_count(entry),
        context=context or "",
        note=note or "",
        pair_key=pair_key,
    )


def _load_file_entries(file_path: str, file_kind: FileKind) -> Tuple[List[UnifiedEntry], SaveFile, str]:
    """Load one revisable file kind and return entries plus save metadata."""
    loaders = {
        FileKind.PO: load_po,
        FileKind.XLIFF: load_xliff,
        FileKind.TS: load_ts,
        FileKind.RESX: load_resx,
        FileKind.STRINGS: load_strings,
    }
    if file_kind not in loaders:
        raise ValueError(
            f"Unsupported single-file revision format: {file_kind.value}. "
            "Use a paired workflow for .txt files."
        )
    return load_single_file(file_path, file_kind, loaders=loaders)


def build_single_file_bundle(file_path: str, file_kind: FileKind) -> ReviewBundle:
    """Build a review bundle for formats that embed their own source text."""
    entries, write_file, _ = _load_file_entries(file_path, file_kind)
    items = [build_review_item(entry) for entry in entries if has_reviewable_translation(entry)]
    return ReviewBundle(
        file_kind=file_kind,
        entries=entries,
        write_file=write_file,
        generated_output_path=build_revision_output_path(file_path),
        items=items,
    )


def build_paired_bundle(
    source_file: str,
    translated_file: str,
    file_kind: FileKind,
) -> ReviewBundle:
    """Build a review bundle by pairing translated entries with a source file."""
    source_entries, _, _ = _load_file_entries(source_file, file_kind)
    translated_entries, write_file, _ = _load_file_entries(translated_file, file_kind)
    pairs, warnings = pair_entries_by_context_or_index(
        source_entries,
        translated_entries,
        source_file=source_file,
        include_entry=has_reviewable_translation,
    )

    items: List[ReviewItem] = []
    for source_entry, translated_entry, key in pairs:
        translated_context, translated_note = get_entry_prompt_context_and_note(translated_entry)
        source_context, source_note = get_entry_prompt_context_and_note(source_entry)
        current_plural_texts = get_plural_texts(translated_entry)
        current_text = current_plural_texts[0] if current_plural_texts else str(translated_entry.msgstr or "")
        items.append(
            ReviewItem(
                entry=translated_entry,
                source_text=str(source_entry.msgid or ""),
                current_text=current_text,
                current_plural_texts=current_plural_texts,
                plural_form_count=0,
                context=_clean(translated_context or source_context),
                note=_join_non_empty([source_note or "", translated_note or ""]),
                pair_key=key,
            )
        )

    return ReviewBundle(
        file_kind=file_kind,
        entries=translated_entries,
        write_file=write_file,
        generated_output_path=build_revision_output_path(translated_file),
        items=items,
        warnings=warnings,
    )


def load_paired_txt_bundle(source_file: str, translated_file: str) -> ReviewBundle:
    """Build a paired revision bundle for line-oriented text files."""
    generated_output_path = build_revision_output_path(translated_file)
    entries, save_txt, _ = load_paired_txt(
        source_file,
        translated_file,
        output_path=generated_output_path,
    )
    items = [
        ReviewItem(
            entry=entry,
            source_text=entry.msgid,
            current_text=entry.msgstr,
            current_plural_texts=[],
            plural_form_count=0,
            context=entry.msgctxt,
            note="",
            pair_key=entry.msgctxt,
        )
        for entry in entries
        if has_reviewable_translation(entry)
    ]
    return ReviewBundle(
        file_kind=FileKind.TXT,
        entries=entries,
        write_file=save_txt,
        generated_output_path=generated_output_path,
        items=items,
    )


def load_review_bundle(
    translated_file: str,
    source_file: str | None = None,
) -> ReviewBundle:
    """Load the appropriate revision bundle for the translated file and optional source file."""
    file_kind = detect_file_kind(translated_file)

    if source_file:
        source_kind = detect_file_kind(source_file)
        if source_kind != file_kind:
            raise ValueError(
                f"--source-file type mismatch: expected .{file_kind.value}, got .{source_kind.value}"
            )

    if file_kind in (FileKind.PO, FileKind.XLIFF, FileKind.TS):
        return build_single_file_bundle(translated_file, file_kind)

    if file_kind == FileKind.ANDROID_XML:
        if not source_file:
            raise ValueError(
                "--source-file is required for .xml revision runs because the translated file "
                "does not retain the original source text."
            )
        entries, write_file, _, warnings = load_paired_android_xml(
            source_file,
            translated_file,
        )
        items = [build_review_item(entry) for entry in entries if has_reviewable_translation(entry)]
        return ReviewBundle(
            file_kind=file_kind,
            entries=entries,
            write_file=write_file,
            generated_output_path=build_revision_output_path(translated_file),
            items=items,
            warnings=warnings,
        )

    if file_kind == FileKind.TXT:
        if not source_file:
            raise ValueError("--source-file is required for .txt revision runs.")
        return load_paired_txt_bundle(source_file, translated_file)

    if file_kind in (FileKind.STRINGS, FileKind.RESX):
        if not source_file:
            raise ValueError(
                f"--source-file is required for .{file_kind.value} revision runs because "
                "the translated file does not retain the original source text."
            )
        return build_paired_bundle(source_file, translated_file, file_kind)

    raise ValueError(
        "Unsupported file type. Use .po, .xlf/.xliff, .ts, .resx, .strings, .txt, or Android .xml"
    )


def apply_revision_to_item(item: ReviewItem, result: RevisionResult) -> bool:
    """Validate the complete revision before writing any slot."""
    if result.action != "update":
        return False

    if item.plural_form_count:
        candidate = TranslationResult(text=result.text, plural_texts=result.plural_texts)
        # Revision must never broadcast one wording over distinct existing slots.
        if item.plural_form_count > 1 and (
            len(result.plural_texts) != item.plural_form_count
            or not all(form.strip() for form in result.plural_texts)
        ):
            prepared, issue = {}, "plural slot alignment"
        else:
            prepared, issue = prepare_plural_forms(item.entry, candidate, form_issue)
        if not issue and list(prepared.values()) == item.current_plural_texts:
            return False
    else:
        text, issue = check_slot((item.source_text,), result.text, form_issue)
        if not _clean(text) or text == item.current_text:
            return False

    if issue:
        result.issues.append(TaskIssue(
            code="revise.placeholder_attention" if "placeholder" in issue else "revise.other",
            message=f"Update rejected. Check {issue}.",
            severity="warning",
            origin="deterministic",
        ))
        return False

    if item.plural_form_count:
        item.entry.msgstr_plural.update(prepared)
        item.entry.msgstr = next(iter(prepared.values()))
    else:
        item.entry.msgstr = text

    if "fuzzy" not in item.entry.flags:
        item.entry.flags.append("fuzzy")
    item.entry.status = EntryStatus.FUZZY
    return True


def build_final_output_path(
    translated_file: str,
    explicit_out: str | None = None,
    in_place: bool = False,
) -> str:
    """Resolve the final output location for a revision run."""
    if explicit_out:
        return explicit_out
    if in_place:
        return translated_file
    return build_revision_output_path(translated_file)


def print_change_samples(changes: List[Tuple[ReviewItem, RevisionResult]], limit: int = 10) -> None:
    """Print a short sample of updated entries for operator visibility."""
    if not changes:
        return

    print("Sample updated entries:")
    for item, result in changes[:limit]:
        label = item.pair_key or item.context or item.source_text
        before = item.current_text.replace("\n", "\\n")
        after = (
            result.plural_texts[0]
            if result.plural_texts
            else result.text
        ).replace("\n", "\\n")
        print(f"  - {label}: {before} -> {after}")
        if result.issues:
            for issue in result.issues[:3]:
                print(f"      [{issue.code}] {issue.message}")


def print_issue_samples(issues: List[Tuple[ReviewItem, RevisionResult]], limit: int = 10) -> None:
    """Print a short sample of revision issues returned by the model."""
    if not issues:
        return

    print("Sample revision issues:")
    for item, result in issues[:limit]:
        label = item.pair_key or item.context or item.source_text
        print(f"  - {label}")
        for issue in result.issues[:3]:
            print(f"      [{issue.code}] {issue.message}")


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Configure the standalone CLI for translation revision."""
    parser.description = (
        "Review existing translations against a natural-language instruction and "
        "update only the entries that need a change."
    )
    parser.add_argument(
        "file",
        help="Current translated .po, .xlf/.xliff, .ts, .resx, .strings, .txt, or Android .xml file",
    )
    parser.add_argument(
        "--instruction",
        required=True,
        help="Natural-language revision instruction, for example: change the translation of 'Save' to 'Store'",
    )
    parser.add_argument(
        "--source-file",
        default=None,
        help="Required for Android .xml, .resx, .strings, and .txt revision runs; optional otherwise.",
    )
    add_language_arguments(parser)
    add_provider_arguments(
        parser,
        default_provider_name=DEFAULT_PROVIDER_NAME,
        default_model=DEFAULT_PROVIDER.default_model,
    )
    add_runtime_limit_arguments(parser)
    add_probe_argument(
        parser,
        help_text="Review only the first N reviewable entries.",
    )
    add_max_attempts_argument(parser)
    add_glossary_argument(parser)
    add_rules_arguments(
        parser,
        rules_help="Optional translation rules file (auto: data/locales/<target-lang>/rules.md)",
        rules_str_help="Optional inline translation rules",
    )
    parser.add_argument("--out", default=None, help="Output path (default: <input>-revised.<ext>)")
    parser.add_argument("--in-place", action="store_true", help="Overwrite the translated input file")
    parser.add_argument("--dry-run", action="store_true", help="Review and report changes without writing output")
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone parser for translation revision."""
    return build_task_parser(configure_parser)


def run_from_args(args: argparse.Namespace) -> None:
    """Execute translation revision from parsed CLI arguments."""
    configure_stdio()
    model_name = resolve_provider_model(args.provider, args.model)

    if args.out and args.in_place:
        raise CliError("--out and --in-place cannot be used together")
    if args.max_attempts <= 0:
        raise CliError("--max-attempts must be greater than 0")

    try:
        review_bundle = load_review_bundle(args.file, source_file=args.source_file)
    except ValueError as exc:
        raise CliError(str(exc)) from exc

    try:
        review_items = limit_review_items(review_bundle.items, args.num_messages)
        batch_size, parallel_requests, limits_mode = normalize_limits(
            total_items=len(review_items),
            batch_size_arg=args.batch_size,
            parallel_arg=args.parallel_requests,
        )
    except ValueError as exc:
        raise CliError(str(exc)) from exc

    if not review_items:
        print("No translated entries found to review.")
        return

    runtime_context = build_task_runtime_context(
        provider_name=args.provider,
        target_lang=args.target_lang,
        flex_mode=args.flex_mode,
        seed=args.seed,
        explicit_glossary_path=args.glossary,
        explicit_rules_path=args.rules,
        inline_rules=args.rules_str,
    )
    provider = runtime_context.provider
    client = runtime_context.client
    resource_context = runtime_context.resources
    vocabulary = build_scoped_vocabulary_entries(resource_context.glossary_text)
    revision_config = build_revision_generation_config(
        args.thinking_level,
        provider=provider,
        system_instruction=build_revision_system_instruction(args.target_lang),
        project_rules=resource_context.project_rules,
        flex_mode=args.flex_mode,
        seed=args.seed,
    )
    final_output_path = build_final_output_path(
        translated_file=args.file,
        explicit_out=args.out,
        in_place=args.in_place,
    )

    print_startup_configuration(
        *model_configuration(
            provider, model_name, flex_mode=args.flex_mode, thinking_level=args.thinking_level,
            seed=args.seed, parallel_requests=parallel_requests, batch_size=batch_size, limits_mode=limits_mode,
        ),
        ("Review items", len(review_items)),
        ("Source file", args.source_file or "embedded in translated file"),
        ("Glossary source", resource_context.glossary_source),
        ("Scoped vocabulary entries", len(vocabulary)),
        ("Rules source", resource_context.rules_source or "none"),
        ("Output path", final_output_path),
        ("Dry run", "yes" if args.dry_run else "no"),
    )
    for warning in review_bundle.warnings:
        print(f"Warning: {warning}")

    all_batches = build_fixed_batches(review_items, batch_size)
    total_batches = len(all_batches)
    print(f"Total batches: {total_batches}")

    async def run_revision() -> Tuple[int, List[Tuple[ReviewItem, RevisionResult]], List[Tuple[ReviewItem, RevisionResult]]]:
        unreviewed = 0
        changed_items: List[Tuple[ReviewItem, RevisionResult]] = []
        issue_items: List[Tuple[ReviewItem, RevisionResult]] = []
        completed_batches = 0

        def build_contents(messages: Messages, _retry: bool) -> Any:
            return build_revision_request_contents(
                messages=messages,
                source_lang=args.source_lang,
                target_lang=args.target_lang,
                instruction=args.instruction,
                vocabulary=None,
                translation_rules=None,
                provider=provider,
            )

        def on_batch_completed(
            batch_index: int,
            batch: List[ReviewItem],
            revisions: Dict[str, RevisionResult],
        ) -> None:
            nonlocal unreviewed, completed_batches

            for index, item in enumerate(batch):
                result = revisions.get(str(index))
                if result is None:
                    unreviewed += 1
                    continue
                changed = apply_revision_to_item(item, result)
                if result.issues:
                    issue_items.append((item, result))
                if changed:
                    changed_items.append((item, result))

            completed_batches += 1
            percent = (completed_batches / total_batches) * 100.0
            print(
                f"Progress: {percent:.1f}% ({completed_batches}/{total_batches} batches), "
                f"changed so far: {len(changed_items)}"
            )

        def complete(item: ReviewItem, result: RevisionResult) -> bool:
            # Keep decisions need no text. Plural updates are validated atomically on apply.
            return result.action == "keep" or item.plural_form_count > 0 or bool(result.text.strip())

        await run_model_batches(
            batches=all_batches,
            parallel_requests=parallel_requests,
            provider=provider,
            client=client,
            model=model_name,
            config=revision_config,
            max_attempts=args.max_attempts,
            build_message=build_review_message_payload,
            vocabulary=vocabulary,
            build_contents=build_contents,
            parse_response=parse_revision_response,
            on_batch_completed=on_batch_completed,
            label="revision batch",
            retries=partial(retry_missing, complete=complete),
            retry_max_attempts=max(2, min(3, args.max_attempts)),
        )

        return unreviewed, changed_items, issue_items

    try:
        unreviewed, changed_items, issue_items = asyncio.run(run_revision())
    except RuntimeError as exc:
        raise CliError(str(exc)) from exc

    print("")
    changed_count = len(changed_items)
    print(f"Reviewed entries: {len(review_items) - unreviewed}")
    if unreviewed:
        print(f"Unreviewed entries: {unreviewed}")
        print("Warning: Revision incomplete. Some entries received no valid decision after retry.")
    print(f"Changed entries: {changed_count}")
    print(f"Entries with revision issues: {len(issue_items)}")

    if not changed_count:
        if issue_items:
            print("No changes applied. Review the reported issues.")
            print_issue_samples(issue_items)
        elif unreviewed:
            print("No changes applied.")
        else:
            print("No changes were needed.")
        return

    print_change_samples(changed_items)
    if issue_items:
        print_issue_samples(issue_items)

    if args.dry_run:
        print("Dry run complete. No file was written.")
        return

    review_bundle.save_callback(final_output_path)

    print("")
    if not unreviewed:
        print("Revision complete.")
    print(f"Saved file: {final_output_path}")
    print("Changed AI-reviewed entries are marked as fuzzy/unfinished for human review.")


def main(argv: list[str] | None = None) -> None:
    """Run the translation revision CLI."""
    run_task_main(
        configure_parser_fn=configure_parser,
        run_from_args_fn=run_from_args,
        argv=argv,
    )


if __name__ == "__main__":
    main()
