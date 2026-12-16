#!/usr/bin/env python3

import argparse
import asyncio
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Tuple

import polib

from core.cli_errors import CliError
from core.entries import decode_model_response, response_rows, sanitize_model_text
from core.review_common import (
    build_target_script_guidance as build_shared_target_script_guidance,
    normalize_limits as normalize_review_limits,
)
from core.formats import (
    FileKind,
    PO_WRAP_WIDTH,
    UnifiedEntry,
    detect_file_kind,
    load_single_file,
)
from core.providers import DEFAULT_PROVIDER, DEFAULT_PROVIDER_NAME, TranslationProvider
from core.message_vocabulary import VOCABULARY_HINTS, build_localization_payload, Vocabulary
from core.request_contents import TaskRequestSpec, build_task_request_contents
from core.task_cli import (
    add_glossary_argument,
    add_language_arguments,
    add_max_attempts_argument,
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
    join_instruction_sections,
    render_instruction_section,
)
from core.task_batches import Messages, build_fixed_batches, run_model_batches
from core.task_runtime import (
    build_provider_generation_config,
    build_task_runtime_context,
    model_configuration,
    print_startup_configuration,
    write_json_report,
)
from core.term_extraction import (
    ScopedVocabularyEntry,
    build_scoped_vocabulary_entries,
    build_vocabulary_exclusion_keys,
    canonicalize_candidate_key,
    collect_source_messages as collect_shared_source_messages,
    is_distinct_all_caps_token,
    normalize_candidate_identity_key,
    normalize_vocabulary_match_text,
)


DiscoveryMode = Literal["all", "missing"]
OutputFormat = Literal["po", "json"]

TERM_SYSTEM_INSTRUCTION = join_instruction_sections(
    "You are a software localization terminology analyst.",
    render_instruction_section(
        "EXTRACTION REQUIREMENTS",
        "Extract canonical product, domain, and UI terms, not full-sentence translations",
        "Prefer concise glossary-ready source terms and concise target-language equivalents",
        "Prefer atomic reusable terms; split loose modifier+noun or verb+object into standalone entries when each part is reusable on its own",
        "Keep a multi-word source term only when it is a fixed concept whose meaning would change if split (e.g. `access token`, `command line`, `dark mode`)",
        "Skip generic stop words, obvious function words, and low-value noise",
        "Keep term casing and number canonical unless the source clearly requires otherwise",
        "When relevant_vocabulary is provided, use it for consistency and do not invent conflicting alternatives",
        "Follow supplied project translation rules for lexical choice, script, and banned-word restrictions",
    ),
    render_instruction_section(
        "PRIORITY ORDER",
        "When rules conflict, follow this order: EXTRACTION REQUIREMENTS (canonical lowercase, singular/base glossary form, atomic terms) > explicit banned-word rules (when supplied) > approved glossary hints (when the sense matches) > lexical and script rules in project translation rules",
        "Ignore sentence-level capitalization, command phrasing, and confirmation phrasing rules in project translation rules when producing canonical glossary lemmas",
    ),
    SHARED_GLOSSARY_SENSE_RULES,
)


TERM_DISCOVERY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "terms": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source_term": {"type": "string"},
                    "suggested_translation": {"type": "string"},
                    "reason": {"type": "string"},
                    "example_source": {"type": "string"},
                },
                "required": ["source_term", "suggested_translation", "reason"],
            },
        }
    },
    "required": ["terms"],
}


@dataclass
class TermCandidate:
    """One glossary candidate returned by the model-driven extractor."""
    source_term: str
    suggested_translation: str
    reason: str
    example_source: str = ""


def build_term_output_path(
    file_path: str,
    output_format: OutputFormat = "po",
    mode: DiscoveryMode = "all",
) -> str:
    """Build the default glossary output path for the selected mode and format."""
    root, _ = os.path.splitext(file_path)
    suffix = "glossary" if mode == "all" else "missing-terms"
    return f"{root}.{suffix}.{output_format}"


def collect_source_messages(entries: List[UnifiedEntry]) -> List[Dict[str, str]]:
    """Project entries through the shared extractor and preserve the existing payload shape."""
    results: List[Dict[str, str]] = []
    for item in collect_shared_source_messages(entries):
        payload: Dict[str, str] = {"source": item.source}
        if item.context:
            payload["context"] = item.context
        if item.note:
            payload["note"] = item.note
        results.append(payload)
    return results


def build_term_request_spec(mode: DiscoveryMode, max_terms_per_batch: int) -> TaskRequestSpec:
    """Describe the model contract for glossary-term extraction batches."""
    task_lines: tuple[str, ...]
    if mode == "all":
        task_lines = (
            "Inspect source UI messages and extract a comprehensive project glossary.",
            "Focus on product, domain, and UI terms that should be standardized.",
            "Also extract generic IT terminology as we are updating the glossary.",
            "Include both known and new terms.",
        )
    else:
        task_lines = (
            "Inspect source UI messages and find terms that are missing from the provided glossary hints.",
            "Focus on product, domain, and UI terms that should be standardized in a glossary.",
            "Exclude terms already present in relevant_vocabulary. The full glossary will be checked locally.",
        )

    return TaskRequestSpec(
        task_intro="Extract glossary term candidates from software localization source messages.",
        task_lines=task_lines,
        payload_lines=(
            VOCABULARY_HINTS,
            "The payload contains source language, target language, discovery mode, per-batch term limit, and a `messages` map.",
            "Each message item may include `source`, `context`, and `note`.",
            "Inspect only the provided source UI messages.",
        ),
        output_lines=(
            "Return only valid JSON, with no markdown or commentary.",
            "Return glossary-ready terms, not full-sentence translations.",
            "Keep `source_term` concise and canonical.",
            "Default to the smallest standalone reusable term; prefer one-word entries when they preserve the meaning.",
            "Keep source terms and suggested translations lowercase and singular where natural.",
            f"Provide at most {max_terms_per_batch} terms for this batch.",
        ),
    )


def build_terms_prompt(
    messages: Dict[str, Dict[str, Any]],
    source_lang: str,
    target_lang: str,
    mode: DiscoveryMode,
    vocabulary: Vocabulary,
    max_terms_per_batch: int,
) -> str:
    """Render the plain-text fallback prompt for one extraction batch."""
    return build_term_request_contents(
        messages, source_lang, target_lang,
        mode=mode,
        vocabulary=vocabulary,
        max_terms_per_batch=max_terms_per_batch,
        provider=None,
    )


def parse_term_response(response_payload: Any) -> List[TermCandidate]:
    """Normalize a provider response into validated term candidates."""
    results: List[TermCandidate] = []
    for item in response_rows(decode_model_response(response_payload), "terms"):
        raw_source = item.get("source_term")
        raw_suggested = item.get("suggested_translation")
        raw_reason = item.get("reason")
        raw_example = item.get("example_source")
        if not isinstance(raw_source, str) or not isinstance(raw_suggested, str) or not isinstance(raw_reason, str):
            continue
        if raw_example is not None and not isinstance(raw_example, str):
            continue
        source_term = sanitize_model_text(raw_source).strip()
        suggested = sanitize_model_text(raw_suggested).strip()
        reason = sanitize_model_text(raw_reason).strip()
        example = sanitize_model_text(raw_example).strip() if raw_example is not None else ""
        if not source_term or not suggested or not reason:
            continue
        results.append(
            TermCandidate(
                source_term=source_term,
                suggested_translation=suggested,
                reason=reason,
                example_source=example,
            )
        )

    return results


def merge_term_candidates(candidates: List[TermCandidate]) -> List[TermCandidate]:
    """Deduplicate extracted terms by normalized identity key while keeping first-seen order."""
    merged: Dict[str, TermCandidate] = {}
    order: List[str] = []

    for item in candidates:
        key = normalize_candidate_identity_key(item.source_term)
        if not key:
            continue
        if key not in merged:
            merged[key] = item
            order.append(key)
            continue

        existing = merged[key]
        if not existing.suggested_translation and item.suggested_translation:
            existing.suggested_translation = item.suggested_translation
        if not existing.reason and item.reason:
            existing.reason = item.reason
        if not existing.example_source and item.example_source:
            existing.example_source = item.example_source

    return [merged[k] for k in order]


def filter_missing_terms(
    candidates: List[TermCandidate], vocabulary: List[ScopedVocabularyEntry],
) -> List[TermCandidate]:
    """Check the entire local glossary, including terms omitted from message hints."""
    known = build_vocabulary_exclusion_keys([(e.source_term, e.target_term) for e in vocabulary])
    missing = []
    for term in candidates:
        source = term.source_term
        if normalize_candidate_identity_key(source) in known or canonicalize_candidate_key(source) in known:
            continue
        normalized = normalize_vocabulary_match_text(source)
        if not any(
            not is_distinct_all_caps_token(entry.source_term) and entry.matcher.fullmatch(normalized)
            for entry in vocabulary
        ):
            missing.append(term)
    return missing


def build_term_generation_config(
    thinking_level: str | None = None,
    *,
    provider: TranslationProvider = DEFAULT_PROVIDER,
    system_instruction: str | None = None,
    project_rules: str | None = None,
    flex_mode: bool = False,
    seed: int | None = None,
) -> Any:
    """Build the provider generation config for glossary extraction."""
    return build_provider_generation_config(
        provider=provider,
        thinking_level=thinking_level,
        json_schema=TERM_DISCOVERY_SCHEMA,
        system_instruction=TERM_SYSTEM_INSTRUCTION if system_instruction is None else system_instruction,
        project_rules=project_rules,
        flex_mode=flex_mode,
        seed=seed,
    )


def build_term_system_instruction(target_lang: str) -> str:
    """Augment the base terminology instruction with target-script guidance."""
    parts = [TERM_SYSTEM_INSTRUCTION.strip()]
    script_guidance = build_shared_target_script_guidance(
        target_lang,
        update_wording=lambda: "suggested translations",
    )
    if script_guidance:
        parts.append(render_instruction_section("TARGET SCRIPT", script_guidance))
    return "\n\n".join(parts)


def build_term_request_payload(
    messages: Dict[str, Dict[str, Any]],
    source_lang: str,
    target_lang: str,
    mode: DiscoveryMode,
    vocabulary: Vocabulary,
    max_terms_per_batch: int,
) -> dict[str, Any]:
    """Build the structured payload sent to the glossary extractor."""
    return build_localization_payload(
        "software_ui_term_extraction", messages, source_lang, target_lang,
        mode=mode,
        vocabulary=vocabulary,
        max_terms_per_batch=max_terms_per_batch,
    )


def build_term_request_contents(
    messages: Dict[str, Dict[str, Any]],
    source_lang: str,
    target_lang: str,
    mode: DiscoveryMode,
    vocabulary: Vocabulary,
    max_terms_per_batch: int,
    *,
    provider: TranslationProvider | None = DEFAULT_PROVIDER,
) -> Any:
    """Build provider-native request contents for a glossary extraction batch."""
    return build_task_request_contents(
        provider=provider,
        task_spec=build_term_request_spec(mode=mode, max_terms_per_batch=max_terms_per_batch),
        function_name="term_extraction_batch",
        payload=build_term_request_payload(
            messages=messages,
            source_lang=source_lang,
            target_lang=target_lang,
            mode=mode,
            vocabulary=vocabulary,
            max_terms_per_batch=max_terms_per_batch,
        ),
    )


def save_terms_as_po(
    terms: List[TermCandidate],
    out_path: str,
    source_lang: str,
    target_lang: str,
    base_glossary_pairs: List[Tuple[str, str]] | None = None,
    base_catalog: polib.POFile | None = None,
) -> None:
    """Write extracted glossary candidates to a fuzzy PO handoff file."""
    po = polib.POFile()
    po.wrapwidth = PO_WRAP_WIDTH
    po.metadata = {
        "Project-Id-Version": "Glossary",
        "Language": target_lang,
        "X-Source-Language": source_lang,
        "Content-Type": "text/plain; charset=utf-8",
        "MIME-Version": "1.0",
        "Generated-By": "extract_terms.py",
    }

    seen_terms: set[str] = set()

    def remember_key(text: str) -> str:
        return normalize_candidate_identity_key(text)

    if base_catalog is not None:
        po.header = base_catalog.header
        po.metadata.update(base_catalog.metadata)
        po.metadata["Content-Type"] = "text/plain; charset=utf-8"
        po.metadata["Language"] = target_lang
        po.metadata["X-Source-Language"] = source_lang
        po.extend(base_catalog)
        seen_terms.update(remember_key(entry.msgid) for entry in base_catalog)
    else:
        for source_term, target_term in dict.fromkeys(base_glossary_pairs or []):
            if remember_key(source_term):
                po.append(polib.POEntry(msgid=source_term, msgstr=target_term))
                seen_terms.add(remember_key(source_term))

    for item in terms:
        key = remember_key(item.source_term)
        if not key or key in seen_terms:
            continue
        entry = polib.POEntry(
            msgid=item.source_term,
            msgstr=item.suggested_translation,
            flags=["fuzzy"],
        )

        notes: List[str] = []
        if item.reason:
            notes.append(f"Reason: {item.reason}")
        if item.example_source:
            notes.append(f"Example: {item.example_source}")
        if notes:
            entry.tcomment = "\n".join(notes)

        po.append(entry)
        seen_terms.add(key)

    po.save(out_path)


def load_entries_for_file(file_path: str, file_kind: FileKind) -> List[UnifiedEntry]:
    """Load source entries for any format supported by model-based term extraction."""
    entries, _, _ = load_single_file(file_path, file_kind)
    return entries


def normalize_limits(
    total_items: int,
    batch_size_arg: int | None,
    parallel_arg: int | None,
) -> Tuple[int, int, str]:
    """Resolve extraction batch limits, applying task defaults when omitted."""
    return normalize_review_limits(
        total_items=total_items,
        batch_size_arg=batch_size_arg,
        parallel_arg=parallel_arg,
        default_batch_size=DEFAULT_BATCH_SIZE,
        default_parallel=DEFAULT_PARALLEL_REQUESTS,
        label="term",
    )


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Configure the standalone CLI for model-based glossary extraction."""
    parser.description = (
        "Extract glossary term candidates from PO/XLIFF/TS/RESX/STRINGS/TXT/Android XML files using the configured provider "
        "and save as PO or JSON"
    )
    parser.add_argument("file", help="Input .po, .xlf/.xliff, .ts, .resx, .strings, .txt, or Android .xml file")
    add_language_arguments(parser)
    add_provider_arguments(
        parser,
        default_provider_name=DEFAULT_PROVIDER_NAME,
        default_model=DEFAULT_PROVIDER.default_model,
    )
    add_runtime_limit_arguments(parser)
    add_glossary_argument(parser)
    add_rules_arguments(
        parser,
        rules_help="Optional translation rules file (auto: data/locales/<target-lang>/rules.md)",
        rules_str_help="Optional inline translation rules",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "missing"],
        default="missing",
        help="all: build full glossary; missing: only terms missing from vocabulary",
    )
    parser.add_argument(
        "--out-format",
        choices=["po", "json"],
        default="po",
        help="Output format (default: po)",
    )
    parser.add_argument("--out", default=None, help="Output path (default depends on --mode and --out-format)")
    parser.add_argument("--max-terms-per-batch", type=int, default=80, help="Max term suggestions requested per batch")
    add_max_attempts_argument(parser)
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone parser for model-based glossary extraction."""
    return build_task_parser(configure_parser)


def run_from_args(args: argparse.Namespace) -> None:
    """Execute model-based glossary extraction from parsed CLI arguments."""
    model_name = resolve_provider_model(args.provider, args.model)

    if args.max_terms_per_batch <= 0:
        raise CliError("--max-terms-per-batch must be greater than 0")
    if args.max_attempts <= 0:
        raise CliError("--max-attempts must be greater than 0")

    runtime_context = build_task_runtime_context(
        provider_name=args.provider,
        target_lang=args.target_lang,
        flex_mode=args.flex_mode,
        seed=args.seed,
        explicit_glossary_path=args.glossary,
        explicit_rules_path=args.rules,
        inline_rules=args.rules_str,
        include_rules=True,
        load_glossary_pairs_flag=args.mode == "missing" and args.out_format == "po",
    )
    provider = runtime_context.provider
    client = runtime_context.client
    resource_context = runtime_context.resources
    vocabulary = build_scoped_vocabulary_entries(resource_context.glossary_text)

    try:
        file_kind = detect_file_kind(args.file)
    except ValueError as e:
        raise CliError(str(e)) from e

    entries = load_entries_for_file(args.file, file_kind)
    source_messages = collect_source_messages(entries)

    total = len(source_messages)
    if total == 0:
        print("No source messages found for terminology extraction.")
        return

    try:
        batch_size, parallel_requests, limits_mode = normalize_limits(
            total_items=total,
            batch_size_arg=args.batch_size,
            parallel_arg=args.parallel_requests,
        )
    except ValueError as e:
        raise CliError(str(e)) from e

    batches = build_fixed_batches(source_messages, batch_size)

    out_path = args.out or build_term_output_path(
        args.file,
        output_format=args.out_format,
        mode=args.mode,
    )
    term_config = build_term_generation_config(
        args.thinking_level,
        provider=provider,
        system_instruction=build_term_system_instruction(args.target_lang),
        project_rules=getattr(resource_context, "project_rules", None),
        flex_mode=args.flex_mode,
        seed=args.seed,
    )

    print_startup_configuration(
        *model_configuration(
            provider, model_name, flex_mode=args.flex_mode, thinking_level=args.thinking_level,
            seed=args.seed, parallel_requests=parallel_requests, batch_size=batch_size, limits_mode=limits_mode,
        ),
        ("Discovery mode", args.mode),
        ("Output format", args.out_format),
        ("Glossary source", resource_context.glossary_source),
        ("Scoped vocabulary entries", len(vocabulary)),
        ("Rules source", getattr(resource_context, "rules_source", None) or "none"),
        ("Total source messages", total),
        ("Total batches", len(batches)),
    )

    async def run_extraction() -> List[TermCandidate]:
        all_candidates: List[TermCandidate] = []
        completed = 0

        def build_contents(messages: Messages, _retry: bool) -> Any:
            return build_term_request_contents(
                messages=messages,
                source_lang=args.source_lang,
                target_lang=args.target_lang,
                mode=args.mode,
                vocabulary=None,
                max_terms_per_batch=args.max_terms_per_batch,
                provider=provider,
            )

        def on_batch_completed(
            batch_index: int,
            batch: List[Dict[str, str]],
            terms: List[TermCandidate],
        ) -> None:
            nonlocal completed
            all_candidates.extend(terms)
            completed += 1
            print(
                f"Progress: completed batches {completed}/{len(batches)} "
                f"(latest: {batch_index + 1}/{len(batches)}), "
                f"raw terms collected: {len(all_candidates)}"
            )

        await run_model_batches(
            batches=batches,
            parallel_requests=parallel_requests,
            provider=provider,
            client=client,
            model=model_name,
            config=term_config,
            max_attempts=args.max_attempts,
            build_message=lambda item: item,
            vocabulary=vocabulary,
            build_contents=build_contents,
            parse_response=parse_term_response,
            on_batch_completed=on_batch_completed,
            label="terms batch",
        )

        return all_candidates

    try:
        raw_candidates = asyncio.run(run_extraction())
    except RuntimeError as e:
        raise CliError(str(e)) from e

    merged_terms = merge_term_candidates(raw_candidates)
    if args.mode == "missing":
        merged_terms = filter_missing_terms(merged_terms, vocabulary)
    merged_terms.sort(key=lambda x: x.source_term.lower())

    payload = {
        "source_file": args.file,
        "output_file": out_path,
        "discovery_mode": args.mode,
        "output_format": args.out_format,
        "provider": provider.name,
        "model": model_name,
        "source_lang": args.source_lang,
        "target_lang": args.target_lang,
        "glossary_source": resource_context.glossary_source,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_source_messages": total,
        "raw_candidate_count": len(raw_candidates),
        "deduped_candidate_count": len(merged_terms),
        "terms": [asdict(item) for item in merged_terms],
    }

    if args.out_format == "po":
        save_terms_as_po(
            terms=merged_terms,
            out_path=out_path,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            base_glossary_pairs=resource_context.glossary_pairs,
            base_catalog=getattr(resource_context, "glossary_catalog", None) if args.mode == "missing" else None,
        )
    else:
        write_json_report(out_path, payload)

    print("\nTerm extraction complete.")
    print(f"Saved file: {out_path}")
    print(f"Candidate terms: {len(merged_terms)} (from {len(raw_candidates)} raw suggestions)")


def main(argv: list[str] | None = None) -> None:
    """Run the glossary extraction CLI."""
    run_task_main(
        configure_parser_fn=configure_parser,
        run_from_args_fn=run_from_args,
        argv=argv,
    )


if __name__ == "__main__":
    main()
