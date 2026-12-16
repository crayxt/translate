#!/usr/bin/env python3

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Sequence

from core.cli_errors import CliError
from core.entries import (
    TranslationResult,
    TranslationWarning,
    TRANSLATION_WARNING_CODES,
    apply_translation_to_entry as _apply_translation_to_entry,
    build_entry_source_text,
    build_prompt_message_payload,
    get_entry_prompt_context_and_note,
    get_plural_form_count,
    is_non_empty_text as _is_non_empty_text,
    is_plural_entry,
    parse_response,
    translation_has_content,
)
from core.formats import (
    DEFAULT_TRANSLATION_SCOPE,
    PO_WRAP_WIDTH,
    EntryStatus,
    FileKind,
    ResxEntryAdapter,
    TRANSLATION_SCOPE_ALL,
    TRANSLATION_SCOPE_CHOICES,
    TRANSLATION_SCOPE_UNFINISHED,
    TRANSLATION_SCOPE_UNTRANSLATED,
    TSEntryAdapter,
    UnifiedEntry,
    build_output_path,
    detect_file_kind,
    load_android_xml,
    load_xliff,
    load_paired_android_xml,
    load_po,
    load_resx,
    load_single_file,
    load_strings,
    load_ts,
    load_txt,
    select_work_items,
)
from core.formats.base import _build_unified_entry as _core_build_unified_entry
from core.formats.strings import _write_text_with_encoding_fallback
from core.resources import (
    build_language_code_candidates,
    detect_default_text_resource,
    detect_rules_source,
    load_glossary_pairs,
    merge_project_rules,
    parse_glossary_line,
    read_optional_text_file,
    read_optional_glossary_file,
    resolve_resource_path,
)
from core.providers import DEFAULT_PROVIDER, DEFAULT_PROVIDER_NAME, TranslationProvider
from core.request_contents import TaskRequestSpec, build_task_request_contents
from core.task_cli import (
    add_glossary_argument,
    add_language_arguments,
    add_provider_arguments,
    add_rules_arguments,
    add_runtime_limit_arguments,
    build_task_parser,
    resolve_provider_model,
    run_task_main,
)
from core.runtime import (
    MIN_ITEMS_PER_WORKER,
    resolve_runtime_limits,
)
from core.translation_checks import form_issue, translation_issue
from core.message_vocabulary import VOCABULARY_HINTS, build_localization_payload, scope_messages, with_vocabulary
from core.task_batches import (
    BatchRetry,
    Messages,
    build_fixed_batches,
    build_indexed_batch_map,
    retry_missing,
    run_model_batches,
)
from core.task_runtime import (
    build_provider_generation_config,
    build_task_runtime_context,
    model_configuration,
    print_startup_configuration,
    write_json_report,
)
from core.review_common import (
    build_target_script_guidance as build_shared_target_script_guidance,
)
from core.system_instructions import (
    SHARED_GLOSSARY_SENSE_RULES,
    SHARED_LOCALIZATION_INVARIANTS,
    build_priority_order_section,
    join_instruction_sections,
    render_instruction_section,
)
from core.term_extraction import (
    ScopedVocabularyEntry,
    build_scoped_vocabulary_entries,
)

TRANSLATE_BATCH_SIZE = 75
TRANSLATE_PARALLEL_REQUESTS = 4

TRANSLATABLE_INPUT_EXTENSIONS = frozenset(
    {
        ".po",
        ".pot",
        ".xlf",
        ".xliff",
        ".ts",
        ".resx",
        ".strings",
        ".txt",
        ".xml",
    }
)
TRANSLATION_SCAN_EXCLUDED_OUTPUT_SUFFIXES = frozenset(
    {
        ".ai-translated",
        ".glossary",
        ".missing-terms",
        ".prototype-glossary",
        ".prototype-missing-terms",
    }
)
TRANSLATION_SCAN_TOOLKIT_ROOT_EXCLUDED_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        "core",
        "data",
        "docs",
        "logs",
        "tasks",
        "tests",
    }
)
TRANSLATION_SCAN_TOOLKIT_ROOT_EXCLUDED_FILENAMES = frozenset({"requirements.txt"})
TOOLKIT_PROJECT_ROOT = os.path.normcase(os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))

SYSTEM_INSTRUCTION = join_instruction_sections(
    "You are a professional software localization translator.",
    render_instruction_section(
        "TRANSLATION REQUIREMENTS",
        "Preserve source meaning accurately: do not add, remove, soften, intensify, or reinterpret except where target-language UI conventions or project rules require idiomatic rephrasing",
        "Follow target-language punctuation and capitalization conventions, including converting English Title Case UI labels when the target language uses sentence case",
        "Preserve intentional ALL CAPS emphasis while keeping protected literals in their original case",
        "Translate ONLY the message text, not metadata",
    ),
    build_priority_order_section(),
    SHARED_LOCALIZATION_INVARIANTS,
    SHARED_GLOSSARY_SENSE_RULES,
    render_instruction_section(
        "UI WORDING AND TERMINOLOGY",
        "Identify the UI role first. Distinguish commands, labels, ongoing actions, completed states, and instructions.",
        "Write idiomatic UI text. Restructure clauses and word order as needed while preserving intent, negation, modality, and consequences.",
        "Keep terminology consistent across related messages when the concept is the same.",
    ),
    render_instruction_section(
        "FORMATTING",
        "Preserve line-wrapping markers and explicit line breaks. Use natural wording that fits each line where practical",
        "Avoid unnatural CamelCase in the target language unless source uses intentional branded casing",
    ),
    render_instruction_section(
        "PLURALS",
        "For plural messages, use `source_singular`, `source_plural`, `plural_forms`, and `plural_slots` to produce natural target-language `plural_texts`.",
    ),
)
from core.task_issues import build_task_issue_schema, serialize_task_issue

TRANSLATION_WARNING_CODE_GUIDANCE: Dict[str, str] = {
    "translate.ambiguous_term": "a source term has multiple plausible senses or parts of speech",
    "translate.unclear_source_meaning": "the source meaning is unclear or underspecified",
    "translate.glossary_variant_choice": "multiple approved glossary variants existed and one was chosen",
    "translate.possible_untranslated_token": "a token may have been intentionally preserved or may still need review",
    "translate.placeholder_attention": "placeholders or protected tokens required extra care",
    "translate.length_or_ui_fit_risk": "the translation may be too long or risky for UI fit",
}

TRANSLATION_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "text": {"type": "string"},
                    "plural_texts": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "warnings": {
                        "type": "array",
                        "items": build_task_issue_schema(
                            TRANSLATION_WARNING_CODES,
                            allowed_severities=("warning", "info"),
                        ),
                    },
                },
                "required": ["id", "text"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["translations"],
    "additionalProperties": False,
}


def build_translation_message_payload(
    entry: Any,
    scoped_vocabulary_entries: List[ScopedVocabularyEntry],
) -> Dict[str, Any]:
    """Build one translation payload item with message-scoped glossary hints."""
    return with_vocabulary(build_prompt_message_payload(entry), scoped_vocabulary_entries)


def build_target_script_guidance(target_lang: str) -> str | None:
    """Return target-script guidance for translated text."""
    return build_shared_target_script_guidance(
        target_lang,
        update_wording=lambda: "translated target text",
    )


def build_translation_system_instruction(target_lang: str) -> str:
    """Build the final translation system instruction for the selected language."""
    parts = [SYSTEM_INSTRUCTION.strip()]
    script_guidance = build_target_script_guidance(target_lang)
    if script_guidance:
        parts.append(render_instruction_section("TARGET SCRIPT", script_guidance))
    return "\n\n".join(parts)


def build_translation_generation_config(
    thinking_level: str | None = None,
    *,
    provider: TranslationProvider = DEFAULT_PROVIDER,
    system_instruction: str | None = None,
    project_rules: str | None = None,
    flex_mode: bool = False,
    seed: int | None = None,
) -> Any:
    """Build the provider generation config for translation batches."""
    return build_provider_generation_config(
        provider=provider,
        thinking_level=thinking_level,
        json_schema=TRANSLATION_RESPONSE_SCHEMA,
        system_instruction=SYSTEM_INSTRUCTION if system_instruction is None else system_instruction,
        project_rules=project_rules,
        flex_mode=flex_mode,
        seed=seed,
    )


def build_translation_request_spec(force_non_empty: bool = False) -> TaskRequestSpec:
    """Describe the structured contract for translation batches."""
    non_empty_block = (
        (
            "Every non-plural translation and every plural slot must be non-empty.",
            "Provide your best translation for every required form, even if uncertain.",
        )
        if force_non_empty
        else ()
    )
    return TaskRequestSpec(
        task_intro="Translate each software localization message item.",
        task_lines=(
            "Translate each message independently.",
            "Do not merge messages.",
        ),
        payload_lines=(
            "The payload includes source language, target language, and a `messages` map.",
            "Each non-plural message includes `source` and may also include `context`, `note`, `relevant_vocabulary`, and `retry_instruction`.",
            "Each plural message includes `source_singular`, `source_plural`, `plural_forms`, and `plural_slots`, and may also include `context`, `note`, `relevant_vocabulary`, and `retry_instruction`.",
            VOCABULARY_HINTS,
        ),
        output_lines=(
            "Return only the final JSON.",
            "Keep each translation item's `id` exactly the same as the input key.",
            "For non-plural entries put the translation in `text`.",
            "For plural entries, set `text` to an empty string and return `plural_texts` with exactly `item.plural_forms` entries aligned to `item.plural_slots`; repeat wording if the target language has fewer distinct forms.",
            "Translate both `source_singular` and `source_plural` consistently; put forms in `plural_texts` only, not inside `text`.",
            "Use `warnings` only when a message has a real ambiguity, unclear meaning, risky glossary choice, or another review-worthy concern.",
            "Each warning must be an object with `code`, `message`, and `severity`.",
            f"Allowed warning codes: {', '.join(TRANSLATION_WARNING_CODES)}.",
            *tuple(
                f"Use `{code}` when {description}."
                for code, description in TRANSLATION_WARNING_CODE_GUIDANCE.items()
            ),
            "Use severity `warning` for real ambiguity, uncertainty, or human-review risk.",
            "Use severity `info` for notable but non-risk notes, such as preserved structure or a confident glossary choice worth surfacing.",
            "Keep each warning `message` short and specific to that message.",
            "Do not add warnings for routine confident translations.",
            "Use message `context` and `note` together with each hint's `part_of_speech` and `context_note` to assess `relevant_vocabulary`. If no hint fits, follow the project rules and use natural, consistent terminology.",
            "If a message includes `retry_instruction`, satisfy that exact structural requirement while keeping the translation natural and complete.",
            "Check each translated form for completeness, natural grammar, terminology, exact placeholder counts and positional order, edge whitespace, escapes, line breaks, mnemonics, and protected literals.",
            "Before returning each item, self-check that all source HTML/XML tags are present, well-formed, and keep their tagged segment ownership (do not swap content between different tag pairs).",
            *non_empty_block,
        ),
    )


def build_translation_request_payload(
    messages: Dict[str, Dict[str, Any]],
    source_lang: str,
    target_lang: str,
    translation_rules: str | None = None,
    force_non_empty: bool = False,
) -> dict[str, Any]:
    """Build the structured payload for one translation batch."""
    del force_non_empty
    extra_fields: Dict[str, Any] = {}
    if translation_rules and str(translation_rules).strip():
        extra_fields["translation_rules"] = translation_rules
    return build_localization_payload(
        "software_ui_localization", messages, source_lang, target_lang,
        **extra_fields,
    )


def build_translation_request_contents(
    messages: Dict[str, Dict[str, Any]],
    source_lang: str,
    target_lang: str,
    translation_rules: str | None = None,
    *,
    provider: TranslationProvider | None = DEFAULT_PROVIDER,
    force_non_empty: bool = False,
) -> Any:
    """Build provider-native request contents for a translation batch."""
    task_spec = build_translation_request_spec(force_non_empty=force_non_empty)
    payload = build_translation_request_payload(
        messages=messages,
        source_lang=source_lang,
        target_lang=target_lang,
        translation_rules=translation_rules,
        force_non_empty=force_non_empty,
    )
    return build_task_request_contents(
        provider=provider,
        task_spec=task_spec,
        function_name="translation_batch",
        payload=payload,
    )


def build_prompt(
    messages: Dict[str, Dict[str, Any]],
    source_lang: str,
    target_lang: str,
    translation_rules: str | None = None,
    force_non_empty: bool = False,
) -> str:
    """Render the plain-text fallback prompt for one translation batch."""
    return build_translation_request_contents(
        messages, source_lang, target_lang,
        translation_rules=translation_rules,
        force_non_empty=force_non_empty,
        provider=None,
    )


def _entry_status_from_legacy(entry: Any) -> EntryStatus:
    """Infer unified translation status from a legacy entry adapter."""
    if isinstance(entry, TSEntryAdapter):
        from core.formats.ts import _entry_status_from_legacy as ts_entry_status

        return ts_entry_status(entry)
    if isinstance(entry, ResxEntryAdapter) and not getattr(entry, "_translate", True):
        return EntryStatus.SKIPPED
    flags = getattr(entry, "flags", None)
    if isinstance(flags, list) and "fuzzy" in flags:
        return EntryStatus.FUZZY
    return EntryStatus.TRANSLATED if entry.translated() else EntryStatus.UNTRANSLATED


def _build_unified_entry(
    entry: Any,
    file_kind: FileKind,
    commit_callback,
) -> UnifiedEntry:
    """Wrap one legacy entry object in the shared unified-entry model."""
    return _core_build_unified_entry(
        entry=entry,
        file_kind=file_kind,
        status_getter=_entry_status_from_legacy,
        commit_callback=commit_callback,
    )


@dataclass(frozen=True)
class TranslationRunConfig:
    """All runtime options required to execute a translation command."""
    files: List[str]
    source_file: str | None
    source_lang: str
    target_lang: str
    provider: str
    model: str
    thinking_level: str | None
    batch_size: int | None
    parallel_requests: int | None
    glossary: str | None
    rules: str | None
    rules_str: str | None
    translation_scope: str
    flex_mode: bool
    warnings_report: bool
    seed: int | None = None
    dump_request: str | None = None


@dataclass
class TranslationFileJob:
    """Loaded file state plus output metadata for one translation target."""
    file_path: str
    file_kind: FileKind
    entries: List[UnifiedEntry]
    save_callback: Callable[[], None] | None
    output_path: str


@dataclass(frozen=True)
class TranslationQueueItem:
    """One entry scheduled for translation together with its owning file job."""
    job: TranslationFileJob
    entry: UnifiedEntry


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Configure the standalone CLI for translation runs."""
    parser.description = (
        "Pre-process and translate PO, XLIFF, TS, RESX, STRINGS, TXT, or Android XML files using a provider adapter"
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="Input .po, .xlf/.xliff, .ts, .resx, .strings, .txt, or Android .xml file(s) or directory tree(s)",
    )
    parser.add_argument(
        "--source-file",
        default=None,
        help="Required for Android .xml translation runs; use the English source XML that matches the target XML.",
    )
    add_language_arguments(parser)
    add_provider_arguments(
        parser,
        default_provider_name=DEFAULT_PROVIDER_NAME,
        default_model=DEFAULT_PROVIDER.default_model,
    )
    add_runtime_limit_arguments(
        parser, batch_size=TRANSLATE_BATCH_SIZE, parallel_requests=TRANSLATE_PARALLEL_REQUESTS,
    )
    add_glossary_argument(parser)
    add_rules_arguments(
        parser,
        rules_help="Optional translation rules/instructions file (auto: data/locales/<target-lang>/rules.md)",
        rules_str_help="Optional inline translation rules/instructions",
    )
    parser.add_argument(
        "--translation-scope",
        choices=TRANSLATION_SCOPE_CHOICES,
        default=DEFAULT_TRANSLATION_SCOPE,
        help=(
            "Which entries to translate: "
            f"{TRANSLATION_SCOPE_UNFINISHED}=fuzzy+untranslated (default), "
            f"{TRANSLATION_SCOPE_UNTRANSLATED}=untranslated only, "
            f"{TRANSLATION_SCOPE_ALL}=all translatable entries"
        ),
    )
    parser.add_argument(
        "--retranslate-all",
        action="store_true",
        help=f"Compatibility alias for --translation-scope {TRANSLATION_SCOPE_ALL}",
    )
    parser.add_argument(
        "--warnings-report",
        action="store_true",
        help="Write a separate JSON sidecar with per-message translation warnings and ambiguities.",
    )
    parser.add_argument(
        "--dump-request",
        default=None,
        help="Save the prepared HTTP API request(s) (without API key) to this JSON file instead of calling the API.",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone parser for translation runs."""
    return build_task_parser(configure_parser)


def config_from_args(args: argparse.Namespace) -> TranslationRunConfig:
    """Convert parsed CLI arguments into the normalized runtime config."""
    translation_scope = str(args.translation_scope or DEFAULT_TRANSLATION_SCOPE).strip().lower()
    if args.retranslate_all:
        if translation_scope not in (DEFAULT_TRANSLATION_SCOPE, TRANSLATION_SCOPE_ALL):
            raise ValueError(
                "--retranslate-all cannot be combined with --translation-scope "
                f"{translation_scope!r}"
            )
        translation_scope = TRANSLATION_SCOPE_ALL
    return TranslationRunConfig(
        files=list(args.files),
        source_file=args.source_file,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        provider=args.provider,
        model=resolve_provider_model(args.provider, args.model),
        thinking_level=args.thinking_level,
        seed=args.seed,
        batch_size=args.batch_size,
        parallel_requests=args.parallel_requests,
        glossary=args.glossary,
        rules=args.rules,
        rules_str=args.rules_str,
        translation_scope=translation_scope,
        flex_mode=args.flex_mode,
        warnings_report=args.warnings_report,
        dump_request=getattr(args, "dump_request", None),
    )


def build_translation_warnings_output_path(output_path: str) -> str:
    """Build the sidecar JSON path for translation warning reports."""
    root, _ = os.path.splitext(output_path)
    return f"{root}.translation-warnings.json"


def _is_supported_translation_input_file(path: str) -> bool:
    """Return whether a path has a supported translation input extension."""
    return os.path.splitext(path)[1].lower() in TRANSLATABLE_INPUT_EXTENSIONS


def _normalize_scan_path(path: str) -> str:
    """Normalize a path for stable case-insensitive comparisons."""
    return os.path.normcase(os.path.abspath(path))


def _looks_like_generated_translation_artifact(path: str) -> bool:
    """Return whether a path looks like a generated translation-side artifact."""
    root, _ext = os.path.splitext(path)
    normalized_root = str(root or "").strip().lower()
    return any(
        normalized_root.endswith(suffix)
        for suffix in TRANSLATION_SCAN_EXCLUDED_OUTPUT_SUFFIXES
    )


def _should_skip_toolkit_root_scan_file(scan_root: str, candidate: str) -> bool:
    """Return whether a candidate should be pruned when scanning the toolkit repo root."""
    if _normalize_scan_path(scan_root) != TOOLKIT_PROJECT_ROOT:
        return False
    candidate_parent = _normalize_scan_path(os.path.dirname(candidate))
    if candidate_parent != TOOLKIT_PROJECT_ROOT:
        return False
    return os.path.basename(candidate).lower() in TRANSLATION_SCAN_TOOLKIT_ROOT_EXCLUDED_FILENAMES


def _collect_translation_files_from_directory(root_dir: str) -> List[str]:
    """Recursively collect supported translation inputs from a directory tree."""
    collected: List[str] = []
    normalized_root_dir = _normalize_scan_path(root_dir)
    scanning_toolkit_root = normalized_root_dir == TOOLKIT_PROJECT_ROOT
    for current_root, dirnames, filenames in os.walk(root_dir):
        dirnames.sort(key=str.lower)
        if scanning_toolkit_root and _normalize_scan_path(current_root) == TOOLKIT_PROJECT_ROOT:
            dirnames[:] = [
                dirname
                for dirname in dirnames
                if dirname.lower() not in TRANSLATION_SCAN_TOOLKIT_ROOT_EXCLUDED_DIRS
            ]
        for filename in sorted(filenames, key=str.lower):
            candidate = os.path.join(current_root, filename)
            if _is_supported_translation_input_file(candidate):
                if _looks_like_generated_translation_artifact(candidate):
                    continue
                if _should_skip_toolkit_root_scan_file(root_dir, candidate):
                    continue
                collected.append(candidate)
    return collected


def resolve_translation_input_paths(input_paths: List[str]) -> List[str]:
    """Expand file and directory inputs into a validated translation file list."""
    resolved: List[str] = []
    for raw_path in input_paths:
        cleaned_path = str(raw_path or "").strip()
        if not cleaned_path:
            continue
        if os.path.isdir(cleaned_path):
            directory_files = _collect_translation_files_from_directory(cleaned_path)
            if not directory_files:
                raise ValueError(f"No supported translation files found under directory: {cleaned_path}")
            resolved.extend(directory_files)
            continue
        if not os.path.exists(cleaned_path):
            raise ValueError(f"Input file does not exist: {cleaned_path}")
        if not os.path.isfile(cleaned_path):
            raise ValueError(f"Input path is not a file: {cleaned_path}")
        resolved.append(cleaned_path)

    if not resolved:
        raise ValueError("At least one input file or directory is required.")
    return resolved


def build_translation_warning_item(
    entry: Any,
    result: TranslationResult,
    scoped_vocabulary_entries: List[ScopedVocabularyEntry],
    *,
    applied: bool = True,
) -> Dict[str, Any]:
    """Serialize one translated entry and its warnings for the sidecar report."""
    payload = build_translation_message_payload(entry, scoped_vocabulary_entries)
    source_text = payload.get("source")
    if not isinstance(source_text, str) or not source_text.strip():
        source_text = build_entry_source_text(entry)

    translation_text = result.text
    if not _is_non_empty_text(translation_text) and result.plural_texts:
        translation_text = next(
            (text for text in result.plural_texts if _is_non_empty_text(text)),
            "",
        )

    item: Dict[str, Any] = {
        "source": source_text,
        "translation": translation_text,
        "warnings": [
            serialize_task_issue(warning)
            for warning in result.warnings
        ],
    }
    if result.plural_texts:
        item["plural_texts"] = list(result.plural_texts)
    if not applied:
        item["applied"] = False
    for field_name in (
        "source_singular",
        "source_plural",
        "context",
        "note",
        "relevant_vocabulary",
        "plural_forms",
        "plural_slots",
    ):
        if field_name in payload:
            item[field_name] = payload[field_name]
    return item


def write_translation_warning_report(
    *,
    job: TranslationFileJob,
    warning_items: List[Dict[str, Any]],
    provider_name: str,
    model: str,
    source_lang: str,
    target_lang: str,
    source_file: str | None = None,
) -> str:
    """Write the warning sidecar JSON for one translated output file."""
    out_path = build_translation_warnings_output_path(job.output_path)
    payload: Dict[str, Any] = {
        "source_file": job.file_path,
        "output_file": job.output_path,
        "file_kind": job.file_kind.value,
        "provider": provider_name,
        "model": model,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "warning_message_count": len(warning_items),
        "messages": warning_items,
    }
    if source_file:
        payload["paired_source_file"] = source_file
    write_json_report(out_path, payload)
    return out_path


def load_entries_for_translation(file_path: str, source_file: str | None = None):
    """Load entries, save hooks, and warnings for one translation input file."""
    file_kind = detect_file_kind(file_path)

    try:
        if file_kind == FileKind.ANDROID_XML:
            if not source_file:
                raise ValueError(
                    "--source-file is required for .xml translation runs because the translated file "
                    "does not retain the original source text."
                )
            entries, save_callback, output_path, warnings = load_paired_android_xml(source_file, file_path)
            return file_kind, entries, save_callback, output_path, warnings
        loaders = {
            FileKind.PO: load_po,
            FileKind.XLIFF: load_xliff,
            FileKind.TS: load_ts,
            FileKind.RESX: load_resx,
            FileKind.STRINGS: load_strings,
            FileKind.TXT: load_txt,
        }
        return file_kind, *load_single_file(file_path, file_kind, loaders=loaders), []
    except (OSError, ET.ParseError) as exc:
        raise ValueError(f"Failed to load translation input '{file_path}': {exc}") from exc


def _normalize_path(path: str) -> str:
    """Normalize a path for duplicate and conflict detection."""
    return os.path.normcase(os.path.abspath(path))


def validate_translation_files(file_paths: List[str], source_file: str | None = None) -> FileKind:
    """Validate translation inputs and ensure the run uses one compatible file kind."""
    file_paths = resolve_translation_input_paths(file_paths)
    expected_kind: FileKind | None = None
    seen_inputs: dict[str, str] = {}
    seen_outputs: dict[str, tuple[str, str]] = {}

    for file_path in file_paths:
        normalized_input = _normalize_path(file_path)
        if normalized_input in seen_inputs:
            raise ValueError(f"Duplicate input file: {file_path}")
        seen_inputs[normalized_input] = file_path

        file_kind = detect_file_kind(file_path)
        if expected_kind is None:
            expected_kind = file_kind
        elif file_kind != expected_kind:
            raise ValueError("Multi-file translation requires all input files to use the same format.")

        output_path = build_output_path(file_path, file_kind)
        normalized_output = _normalize_path(output_path)
        conflict = seen_outputs.get(normalized_output)
        if conflict is not None:
            raise ValueError(
                f"Conflicting output path '{output_path}' for inputs '{conflict[0]}' and '{file_path}'."
            )
        seen_outputs[normalized_output] = (file_path, output_path)

    for normalized_output, (source_input, output_path) in seen_outputs.items():
        if normalized_output in seen_inputs:
            target_input = seen_inputs[normalized_output]
            raise ValueError(
                f"Output path '{output_path}' for input '{source_input}' would overwrite input file '{target_input}'."
            )

    if expected_kind is None:
        raise ValueError("At least one input file is required.")

    if expected_kind == FileKind.ANDROID_XML:
        if len(file_paths) != 1:
            raise ValueError("Android .xml translation currently supports one target file at a time.")
        if not source_file:
            raise ValueError(
                "--source-file is required for .xml translation runs because the translated file "
                "does not retain the original source text."
            )
        if not os.path.exists(source_file):
            raise ValueError(f"Source file does not exist: {source_file}")
        if not os.path.isfile(source_file):
            raise ValueError(f"Source file is not a file: {source_file}")
        source_kind = detect_file_kind(source_file)
        if source_kind != expected_kind:
            raise ValueError(
                f"--source-file type mismatch: expected .{expected_kind.value}, got .{source_kind.value}"
            )
    elif source_file:
        raise ValueError("--source-file is currently supported only for Android .xml translation runs.")

    return expected_kind


def load_translation_jobs(file_paths: List[str], source_file: str | None = None) -> List[TranslationFileJob]:
    """Load all translation inputs into file jobs with output metadata."""
    jobs: List[TranslationFileJob] = []
    for file_path in file_paths:
        file_kind, entries, save_callback, output_path, warnings = load_entries_for_translation(
            file_path,
            source_file=source_file,
        )
        for warning in warnings:
            print(f"Warning: {warning}")
        jobs.append(
            TranslationFileJob(
                file_path=file_path,
                file_kind=file_kind,
                entries=entries,
                save_callback=save_callback,
                output_path=output_path,
            )
        )
    return jobs


def build_translation_queue(
    jobs: List[TranslationFileJob],
    *,
    translation_scope: str,
) -> List[TranslationQueueItem]:
    """Flatten loaded file jobs into the actual per-entry translation queue."""
    queue: List[TranslationQueueItem] = []
    for job in jobs:
        for entry in select_work_items(job.entries, translation_scope=translation_scope):
            queue.append(TranslationQueueItem(job=job, entry=entry))
    return queue


def apply_translation_to_entry(entry: Any, result: TranslationResult) -> bool:
    return _apply_translation_to_entry(entry, result, check_form=form_issue)


def build_rejection_warning(issue: str) -> TranslationWarning:
    if issue != "tags":
        return TranslationWarning(
            code="translate.placeholder_attention" if "placeholder" in issue else "translate.format_mismatch",
            message=f"Translation rejected. Check {issue}.",
            severity="warning",
            origin="deterministic",
        )
    return TranslationWarning(
        code="translate.tag_mismatch",
        message="Candidate translation was rejected because source HTML/XML tags were not preserved. Translation was not applied.",
        severity="warning",
        origin="deterministic",
    )


def build_batches(
    work_items: List[TranslationQueueItem],
    parallel_requests: int,
    batch_size: int,
) -> List[List[TranslationQueueItem]]:
    """Split translation work into batches, including a small-file balancing mode."""
    total = len(work_items)
    all_batches: List[List[TranslationQueueItem]] = []
    small_file_threshold = parallel_requests * batch_size
    if 0 < total < small_file_threshold:
        worker_count = min(parallel_requests, max(math.ceil(total / batch_size), total // MIN_ITEMS_PER_WORKER))
        if worker_count < 2:
            print(f"Found {total} items to translate. Small file mode: using 1 batch (minimum items/worker not met).")
            return [work_items]

        base = total // worker_count
        remainder = total % worker_count
        start = 0
        for worker_index in range(worker_count):
            size = base + (1 if worker_index < remainder else 0)
            end = start + size
            all_batches.append(work_items[start:end])
            start = end
        print(
            f"Found {total} items to translate. Small file mode: split evenly into {worker_count} parallel batches "
            f"(min batch size: {min(len(batch) for batch in all_batches)})."
        )
        return all_batches

    all_batches = build_fixed_batches(work_items, batch_size)
    print(f"Found {total} items to translate. Running up to {parallel_requests} batch requests in parallel.")
    return all_batches


def translation_retries(
    batch: Sequence[TranslationQueueItem],
    messages: Messages,
    translations: Dict[str, TranslationResult],
) -> Iterator[BatchRetry]:
    def complete(item: TranslationQueueItem, result: TranslationResult) -> bool:
        return translation_has_content(result) if is_plural_entry(item.entry) else _is_non_empty_text(result.text)

    # Keep diagnostics for unusable answers without ever applying their text.
    diagnostics = {}
    for index, item in enumerate(batch):
        key = str(index)
        result = translations.get(key)
        if result is None or complete(item, result):
            continue
        warnings = list(result.warnings)
        if not is_plural_entry(item.entry) and translation_has_content(result):
            warnings.append(build_rejection_warning("missing singular text"))
        if warnings:
            diagnostics[key] = TranslationResult(warnings=warnings)

    yield from retry_missing(batch, messages, translations, complete=complete)
    for key, diagnostic in diagnostics.items():
        translations.setdefault(key, diagnostic)

    # Include newly recovered translations in the structural pass.
    issues = {}
    for i, item in enumerate(batch):
        result = translations.get(str(i))
        if translation_has_content(result) and (issue := translation_issue(item.entry, result)):
            issues[i] = issue
    if not issues:
        return

    def accepted(index: int, result: TranslationResult) -> bool:
        return complete(batch[index], result) and not translation_issue(batch[index].entry, result)

    yield BatchRetry(
        messages={
            str(i): {**messages[str(i)], "retry_instruction": f"Preserve {issue} exactly."}
            for i, issue in issues.items()
        },
        label="tag-rejections" if set(issues.values()) == {"tags"} else "structure-rejections",
        reason="failed structural checks",
        accept=accepted,
    )


async def run_translation_batches(
    *,
    provider: TranslationProvider,
    client: Any,
    model: str,
    translation_config: Any,
    all_batches: List[List[TranslationQueueItem]],
    total: int,
    parallel_requests: int,
    source_lang: str,
    target_lang: str,
    project_rules: str | None,
    scoped_vocabulary_entries: List[ScopedVocabularyEntry],
    warning_items_by_output_path: Dict[str, List[Dict[str, Any]]] | None = None,
) -> tuple[int, set[str]]:
    """Run translation batches, apply results, and track touched outputs."""
    batches = len(all_batches)

    translated_count = 0
    completed_batches = 0
    touched_output_paths: set[str] = set()

    def build_contents(messages: Messages, retry: bool) -> Any:
        return build_translation_request_contents(
            messages, source_lang, target_lang, project_rules,
            provider=provider, force_non_empty=retry,
        )

    def on_batch_completed(
        batch_index: int,
        batch: List[TranslationQueueItem],
        translations: Dict[str, TranslationResult],
    ) -> None:
        nonlocal translated_count, completed_batches
        batch_translated = 0
        touched_jobs: dict[str, TranslationFileJob] = {}
        for i, item in enumerate(batch):
            result = translations.get(str(i))
            entry = item.entry
            if not result:
                continue
            applied = apply_translation_to_entry(entry, result)
            if warning_items_by_output_path is not None:
                if applied:
                    if result.warnings:
                        warning_items_by_output_path.setdefault(item.job.output_path, []).append(
                            build_translation_warning_item(entry, result, scoped_vocabulary_entries)
                        )
                elif translation_has_content(result) and (issue := translation_issue(entry, result)):
                    rejected_result = TranslationResult(
                        text=result.text,
                        plural_texts=list(result.plural_texts),
                        warnings=[*result.warnings, build_rejection_warning(issue)],
                    )
                    warning_items_by_output_path.setdefault(item.job.output_path, []).append(
                        build_translation_warning_item(
                            entry,
                            rejected_result,
                            scoped_vocabulary_entries,
                            applied=False,
                        )
                    )
                elif result.warnings:
                    warning_items_by_output_path.setdefault(item.job.output_path, []).append(
                        build_translation_warning_item(entry, result, scoped_vocabulary_entries, applied=False)
                    )
            if applied:
                if "fuzzy" not in entry.flags:
                    entry.flags.append("fuzzy")
                batch_translated += 1
                touched_jobs[item.job.output_path] = item.job
                touched_output_paths.add(item.job.output_path)

        translated_count += batch_translated
        completed_batches += 1
        percent = (translated_count / total) * 100
        print(
            f"Progress: {percent:.1f}% ({translated_count}/{total}), "
            f"completed batches: {completed_batches}/{batches} "
            f"(latest: {batch_index + 1}/{batches})"
        )
        for job in touched_jobs.values():
            if job.save_callback:
                job.save_callback()

    await run_model_batches(
        batches=all_batches,
        parallel_requests=parallel_requests,
        provider=provider,
        client=client,
        model=model,
        config=translation_config,
        max_attempts=5,
        label="batch",
        build_message=lambda item: build_prompt_message_payload(item.entry),
        vocabulary=scoped_vocabulary_entries,
        build_contents=build_contents,
        parse_response=parse_response,
        retries=translation_retries,
        on_batch_completed=on_batch_completed,
    )
    return translated_count, touched_output_paths


def dump_translation_requests(
    *,
    dump_path: str,
    provider: TranslationProvider,
    model: str,
    translation_config: Any,
    flex_mode: bool,
    all_batches: List[List[TranslationQueueItem]],
    total: int,
    source_lang: str,
    target_lang: str,
    translation_scope: str,
    project_rules: str | None,
    scoped_vocabulary_entries: List[ScopedVocabularyEntry],
) -> str:
    """Capture and save prepared HTTP API requests for all translation batches without sending them."""
    batch_count = len(all_batches)
    captured_requests: List[Dict[str, Any]] = []
    for batch_index, batch in enumerate(all_batches):
        messages = scope_messages(
            build_indexed_batch_map(batch, lambda item: build_prompt_message_payload(item.entry)),
            scoped_vocabulary_entries,
        )
        contents = build_translation_request_contents(
            messages,
            source_lang,
            target_lang,
            project_rules,
            provider=provider,
            force_non_empty=False,
        )
        http_request = provider.capture_http_request(
            model=model,
            contents=contents,
            config=translation_config,
            flex_mode=flex_mode,
        )
        captured_requests.append(
            {
                "batch_index": batch_index + 1,
                "batch_count": batch_count,
                "message_count": len(batch),
                **http_request,
            }
        )

    out_path = os.path.abspath(dump_path)
    parent_dir = os.path.dirname(out_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    payload: Dict[str, Any] = {
        "task": "translate",
        "provider": provider.name,
        "model": model,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "translation_scope": translation_scope,
        "total_messages": total,
        "total_batches": batch_count,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "requests": captured_requests,
    }
    write_json_report(out_path, payload)
    return out_path


def run_translation(config: TranslationRunConfig) -> None:
    """Execute a full translation run from normalized runtime config."""
    try:
        resolved_files = resolve_translation_input_paths(config.files)
        file_kind = validate_translation_files(resolved_files, source_file=config.source_file)
        file_jobs = load_translation_jobs(resolved_files, source_file=config.source_file)
    except ValueError as exc:
        raise CliError(str(exc)) from exc

    dump_request_path = str(config.dump_request or "").strip() or None
    runtime_context = build_task_runtime_context(
        provider_name=config.provider,
        target_lang=config.target_lang,
        flex_mode=config.flex_mode,
        seed=config.seed,
        explicit_glossary_path=config.glossary,
        explicit_rules_path=config.rules,
        inline_rules=config.rules_str,
        create_client=dump_request_path is None,
    )
    provider = runtime_context.provider
    client = runtime_context.client
    resource_context = runtime_context.resources

    work_items = build_translation_queue(file_jobs, translation_scope=config.translation_scope)
    total = len(work_items)
    if total == 0:
        if config.translation_scope == TRANSLATION_SCOPE_ALL:
            print("No translatable messages found.")
        elif config.translation_scope == TRANSLATION_SCOPE_UNTRANSLATED:
            print("No untranslated messages found.")
        else:
            print("No untranslated or fuzzy messages found.")
        return

    try:
        batch_size, parallel_requests, limits_mode = resolve_runtime_limits(
            total_items=total,
            batch_size_arg=config.batch_size,
            parallel_arg=config.parallel_requests,
        )
    except ValueError as exc:
        raise CliError(str(exc)) from exc

    translation_config = build_translation_generation_config(
        config.thinking_level,
        provider=provider,
        system_instruction=build_translation_system_instruction(config.target_lang),
        project_rules=resource_context.project_rules,
        flex_mode=config.flex_mode,
        seed=config.seed,
    )
    scoped_vocabulary_entries = build_scoped_vocabulary_entries(resource_context.glossary_text)

    print_startup_configuration(
        ("Input files", len(file_jobs)),
        ("File kind", file_kind.value),
        *model_configuration(
            provider, config.model, flex_mode=config.flex_mode, thinking_level=config.thinking_level,
            seed=config.seed, parallel_requests=parallel_requests, batch_size=batch_size, limits_mode=limits_mode,
        ),
        ("Translation scope", config.translation_scope),
        ("Warnings report", "yes" if config.warnings_report else "no"),
        ("Glossary source", resource_context.glossary_source),
        ("Scoped vocabulary entries", len(scoped_vocabulary_entries)),
        ("Rules source", resource_context.rules_source or "none"),
        ("Source file", config.source_file or "embedded in input file"),
    )
    all_batches = build_batches(work_items, parallel_requests, batch_size)
    print(f"Total batches: {len(all_batches)}")
    if dump_request_path is not None:
        saved_dump_path = dump_translation_requests(
            dump_path=dump_request_path,
            provider=provider,
            model=config.model,
            translation_config=translation_config,
            flex_mode=config.flex_mode,
            all_batches=all_batches,
            total=total,
            source_lang=config.source_lang,
            target_lang=config.target_lang,
            translation_scope=config.translation_scope,
            project_rules=None,
            scoped_vocabulary_entries=scoped_vocabulary_entries,
        )
        print(f"\nSaved prepared HTTP request(s) (without API key) to: {saved_dump_path}")
        print("No API requests were sent and no translation files were modified.")
        return

    work_output_paths = {item.job.output_path for item in work_items}
    warning_items_by_output_path: Dict[str, List[Dict[str, Any]]] | None = (
        {job.output_path: [] for job in file_jobs if job.output_path in work_output_paths}
        if config.warnings_report
        else None
    )

    try:
        translated_count, touched_output_paths = asyncio.run(
            run_translation_batches(
                provider=provider,
                client=client,
                model=config.model,
                translation_config=translation_config,
                all_batches=all_batches,
                total=total,
                parallel_requests=parallel_requests,
                source_lang=config.source_lang,
                target_lang=config.target_lang,
                project_rules=None,
                scoped_vocabulary_entries=scoped_vocabulary_entries,
                warning_items_by_output_path=warning_items_by_output_path,
            )
        )
    except RuntimeError as exc:
        raise CliError(str(exc)) from exc

    saved_jobs = [job for job in file_jobs if job.output_path in touched_output_paths]
    for job in saved_jobs:
        if job.save_callback:
            job.save_callback()

    warning_report_paths: List[str] = []
    if warning_items_by_output_path is not None:
        report_jobs = [
            job
            for job in file_jobs
            if job.output_path in touched_output_paths or warning_items_by_output_path.get(job.output_path)
        ]
        for job in report_jobs:
            warning_report_paths.append(
                write_translation_warning_report(
                    job=job,
                    warning_items=warning_items_by_output_path.get(job.output_path, []),
                    provider_name=provider.name,
                    model=config.model,
                    source_lang=config.source_lang,
                    target_lang=config.target_lang,
                    source_file=config.source_file,
                )
            )

    if translated_count < total:
        print(f"\nTranslation incomplete. {total - translated_count} of {total} entries were not applied.")
    else:
        print("\nTranslation complete.")
    skipped_without_work = len(file_jobs) - len(work_output_paths)
    if skipped_without_work > 0:
        label = "file" if skipped_without_work == 1 else "files"
        print(f"Skipped {skipped_without_work} fully translated {label} with no work items.")
    if not saved_jobs:
        print("No output files were written.")
    elif len(saved_jobs) == 1:
        print(f"Saved file: {saved_jobs[0].output_path}")
    else:
        print(f"Saved files ({len(saved_jobs)}):")
        for job in saved_jobs:
            print(f"- {job.output_path}")
    if warning_report_paths:
        if len(warning_report_paths) == 1:
            print(f"Saved warnings report: {warning_report_paths[0]}")
        else:
            print(f"Saved warnings reports ({len(warning_report_paths)}):")
            for path in warning_report_paths:
                print(f"- {path}")
    print("All AI-generated translations are marked as fuzzy/unfinished for human review.")


def run_from_args(args: argparse.Namespace) -> None:
    """Execute translation from parsed CLI arguments."""
    try:
        config = config_from_args(args)
    except ValueError as exc:
        raise CliError(str(exc)) from exc
    run_translation(config)


def main(argv: list[str] | None = None) -> None:
    """Run the translation CLI."""
    run_task_main(
        configure_parser_fn=configure_parser,
        run_from_args_fn=run_from_args,
        argv=argv,
    )


if __name__ == "__main__":
    main()
