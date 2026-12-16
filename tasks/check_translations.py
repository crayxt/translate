#!/usr/bin/env python3

import argparse
import asyncio
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

from core.cli_errors import CliError
from core.review_common import (
    build_target_script_guidance as build_shared_target_script_guidance,
    has_reviewable_translation as has_shared_reviewable_translation,
    get_translation_plural_forms,
    limit_items,
    normalize_limits as normalize_review_limits,
    plural_key_sort_key,
)
from core.entries import (
    build_source_message_payload, check_slot, decode_model_response, indexed_response_rows, plural_sources_for_slot,
)
from core.translation_checks import form_issue
from core.formats import (
    FileKind,
    UnifiedEntry,
    build_entry_source_text,
    detect_file_kind,
    load_po,
    load_single_file,
    load_ts,
    load_xliff,
)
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
from core.system_instructions import (
    SHARED_GLOSSARY_SENSE_RULES,
    SHARED_LOCALIZATION_INVARIANTS,
    build_priority_order_section,
    join_instruction_sections,
    render_instruction_section,
)
from core.runtime import DEFAULT_BATCH_SIZE, DEFAULT_PARALLEL_REQUESTS
from core.task_batches import Messages, build_fixed_batches, retry_missing, run_model_batches
from core.task_runtime import (
    build_provider_generation_config,
    build_task_runtime_context,
    model_configuration,
    print_startup_configuration,
    write_json_report,
)
from core.task_issues import (
    TaskIssue,
    build_task_issue_schema,
    dedupe_task_issues,
    normalize_task_issue,
    serialize_task_issue,
)


DEFAULT_CHECK_BATCH_SIZE = DEFAULT_BATCH_SIZE
DEFAULT_CHECK_PARALLEL = DEFAULT_PARALLEL_REQUESTS

CHECK_SYSTEM_INSTRUCTION = join_instruction_sections(
    "You are a software localization QA reviewer.",
    render_instruction_section(
        "QA REQUIREMENTS",
        "Inflection and derivation are acceptable when they preserve the approved lexical choice",
        "Flag missing meaning, added meaning, mistranslation, wrong tone, or broken grammar only when they are real QA issues",
        "Ignore purely stylistic alternatives unless they violate terminology, rules, or UI constraints",
        "Prefer fewer but higher-confidence findings over speculative nitpicks",
    ),
    build_priority_order_section(),
    SHARED_LOCALIZATION_INVARIANTS,
    SHARED_GLOSSARY_SENSE_RULES,
)

CHECK_ISSUE_CODES: tuple[str, ...] = (
    "check.meaning",
    "check.grammar",
    "check.tone",
    "check.terminology",
    "check.placeholder",
    "check.tag",
    "check.accelerator",
    "check.plural",
    "check.fluency",
    "check.script",
    "check.other",
)

CHECK_ISSUE_CODE_GUIDANCE: Dict[str, str] = {
    "check.meaning": "the translation changes, adds, or omits source meaning",
    "check.grammar": "the translation is grammatically broken or clearly malformed",
    "check.tone": "the translation uses the wrong tone or register for the UI text",
    "check.terminology": "the translation violates approved terminology or glossary sense",
    "check.placeholder": "placeholders, variables, or protected tokens are broken",
    "check.tag": "markup or tag structure is broken or altered",
    "check.accelerator": "keyboard accelerators or mnemonic markers are broken",
    "check.plural": "plural handling is incorrect or incomplete",
    "check.fluency": "the translation is unnatural or hard to understand",
    "check.script": "the translation or suggested fix uses the wrong script/alphabet",
    "check.other": "the issue does not fit a more specific code",
}

CHECK_LEGACY_CATEGORY_TO_CODE: Dict[str, str] = {
    "meaning": "check.meaning",
    "grammar": "check.grammar",
    "tone": "check.tone",
    "terminology": "check.terminology",
    "placeholder": "check.placeholder",
    "placeholders": "check.placeholder",
    "tag": "check.tag",
    "tags": "check.tag",
    "accelerator": "check.accelerator",
    "accelerators": "check.accelerator",
    "plural": "check.plural",
    "plurals": "check.plural",
    "fluency": "check.fluency",
    "script": "check.script",
    "other": "check.other",
}


CHECK_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "issues": {
                        "type": "array",
                        "items": build_task_issue_schema(
                            CHECK_ISSUE_CODES,
                            allowed_severities=("error", "warning"),
                            include_fragments=True,
                        ),
                    },
                },
                "required": ["id", "issues"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["results"],
    "additionalProperties": False,
}

CheckIssue = TaskIssue


def build_check_generation_config(
    thinking_level: str | None = None,
    *,
    provider: TranslationProvider = DEFAULT_PROVIDER,
    system_instruction: str | None = None,
    project_rules: str | None = None,
    flex_mode: bool = False,
    seed: int | None = None,
) -> Any:
    """Build the provider generation config for translation QA batches."""
    return build_provider_generation_config(
        provider=provider,
        thinking_level=thinking_level,
        json_schema=CHECK_RESPONSE_SCHEMA,
        system_instruction=CHECK_SYSTEM_INSTRUCTION if system_instruction is None else system_instruction,
        project_rules=project_rules,
        flex_mode=flex_mode,
        seed=seed,
    )


def build_check_output_path(file_path: str) -> str:
    """Build the default JSON report path for a translation QA run."""
    root, _ = os.path.splitext(file_path)
    return f"{root}.translation-check.json"


def load_entries_for_check(file_path: str, file_kind: FileKind) -> List[UnifiedEntry]:
    """Load translated entries for supported QA file kinds."""
    loaders = {FileKind.PO: load_po, FileKind.XLIFF: load_xliff, FileKind.TS: load_ts}
    entries, _, _ = load_single_file(file_path, file_kind, loaders=loaders)
    return entries


def normalize_limits(
    total_items: int,
    batch_size_arg: int | None,
    parallel_arg: int | None,
) -> Tuple[int, int, str]:
    """Resolve QA batch limits, applying check-task defaults when omitted."""
    return normalize_review_limits(
        total_items=total_items,
        batch_size_arg=batch_size_arg,
        parallel_arg=parallel_arg,
        default_batch_size=DEFAULT_CHECK_BATCH_SIZE,
        default_parallel=DEFAULT_CHECK_PARALLEL,
        label="check",
    )


def _normalize_space(text: str) -> str:
    """Collapse whitespace for stable QA comparisons."""
    return " ".join(str(text or "").split())


def get_entry_translation_text(entry: Any) -> str:
    """Return the primary translated text for an entry."""
    plural_forms = get_translation_plural_forms(entry)
    if plural_forms:
        return plural_forms[0]
    return str(getattr(entry, "msgstr", "") or "")


def get_joined_translation_text(entry: Any) -> str:
    """Return all translated text joined for logging and reporting."""
    plural_forms = get_translation_plural_forms(entry)
    if plural_forms:
        return "\n".join(plural_forms)
    return get_entry_translation_text(entry)


def has_reviewable_translation(entry: Any) -> bool:
    """Return whether an entry has translated content worth sending to QA."""
    return has_shared_reviewable_translation(
        entry,
        plural_texts=get_translation_plural_forms(entry),
    )


def select_review_entries(entries: List[UnifiedEntry]) -> List[UnifiedEntry]:
    """Filter a file down to entries that have reviewable translations."""
    return [entry for entry in entries if has_reviewable_translation(entry)]


def limit_review_entries(entries: List[UnifiedEntry], num_messages: int | None) -> List[UnifiedEntry]:
    """Apply an optional prefix limit to the QA candidate list."""
    return limit_items(entries, num_messages)



def build_target_script_guidance(target_lang: str) -> str | None:
    """Return target-script guidance tailored for QA suggested fixes."""
    return build_shared_target_script_guidance(
        target_lang,
        update_wording=lambda: "suggested target text",
    )


def build_check_system_instruction(target_lang: str) -> str:
    """Build the final QA system instruction for the selected target language."""
    parts = [CHECK_SYSTEM_INSTRUCTION.strip()]
    script_guidance = build_target_script_guidance(target_lang)
    if script_guidance:
        parts.append(
            render_instruction_section(
                "TARGET SCRIPT",
                "Suggested fixes must use the actual target-language alphabet/script.",
                script_guidance,
            )
        )
    return "\n\n".join(parts)


def build_check_request_spec() -> TaskRequestSpec:
    """Describe the structured input/output contract for QA batches."""
    return TaskRequestSpec(
        task_intro="Review each software localization translation item.",
        task_lines=(
            "Review each item independently against the source and current translation.",
        ),
        payload_lines=(
            VOCABULARY_HINTS,
            "The payload contains source language, target language, and a `messages` map.",
            "Each non-plural message item includes `source` and `translation`, and may also include `context` and `note`.",
            "Each plural message item includes `source_singular`, `source_plural`, `plural_forms`, `plural_slots`, `translation`, and may also include `translation_plural_forms`, `context`, and `note`.",
        ),
        output_lines=(
            "Return only valid JSON, with no markdown or commentary.",
            "Keep each result `id` exactly the same as the input key.",
            "Return one result for every input ID.",
            "Return an empty `issues` list when the translation is acceptable.",
            "Each issue must be an object with `code`, `message`, and `severity`.",
            f"Allowed issue codes: {', '.join(CHECK_ISSUE_CODES)}.",
            *tuple(
                f"Use `{code}` when {description}."
                for code, description in CHECK_ISSUE_CODE_GUIDANCE.items()
            ),
            "Use severity `error` for broken placeholders, tags, accelerators, terminology violations (only when the matched glossary entry's sense applies), or incorrect meaning.",
            "Use severity `warning` for likely but less certain QA issues.",
            "`suggested_translation` is optional and should be included only when you can provide a clear fix.",
            "If you provide `suggested_translation`, it must use the real target-language alphabet/script.",
            "For plural items, review `translation_plural_forms` against both `source_singular` and `source_plural`, not only the first translated form.",
            "Do not duplicate the same issue in multiple phrasings.",
            "Do not flag a terminology issue solely because the translation uses an inflected or derived form instead of the exact glossary dictionary form.",
        ),
    )


def build_check_request_payload(
    messages: Dict[str, Dict[str, Any]],
    source_lang: str,
    target_lang: str,
    vocabulary: Vocabulary,
    translation_rules: str | None = None,
) -> dict[str, Any]:
    """Build the structured payload for a QA batch."""
    extra_fields: Dict[str, Any] = {}
    if translation_rules and str(translation_rules).strip():
        extra_fields["translation_rules"] = translation_rules
    return build_localization_payload(
        "software_ui_localization_qa", messages, source_lang, target_lang,
        vocabulary=vocabulary,
        **extra_fields,
    )


def build_check_request_contents(
    messages: Dict[str, Dict[str, Any]],
    source_lang: str,
    target_lang: str,
    vocabulary: Vocabulary,
    translation_rules: str | None = None,
    *,
    provider: TranslationProvider | None = DEFAULT_PROVIDER,
) -> Any:
    """Build provider-native request contents for a QA batch."""
    return build_task_request_contents(
        provider=provider,
        task_spec=build_check_request_spec(),
        function_name="translation_check_batch",
        payload=build_check_request_payload(
            messages=messages,
            source_lang=source_lang,
            target_lang=target_lang,
            vocabulary=vocabulary,
            translation_rules=translation_rules,
        ),
    )


def build_check_prompt(
    messages: Dict[str, Dict[str, Any]],
    source_lang: str,
    target_lang: str,
    vocabulary: Vocabulary,
    translation_rules: str | None = None,
) -> str:
    """Render the plain-text fallback prompt for one QA batch."""
    return build_check_request_contents(
        messages, source_lang, target_lang,
        vocabulary=vocabulary,
        translation_rules=translation_rules,
        provider=None,
    )


def build_check_message_payload(entry: Any) -> Dict[str, Any]:
    """Build one QA message payload from a translated entry."""
    payload = build_source_message_payload(entry)
    payload["translation"] = get_entry_translation_text(entry)
    plural_forms = get_translation_plural_forms(entry)
    if plural_forms:
        payload["translation_plural_forms"] = plural_forms
    return payload


def build_deterministic_issues(entry: Any) -> List[CheckIssue]:
    """Check stored translations without normalizing away formatting errors."""
    issues = []
    forms = getattr(entry, "msgstr_plural", None) or {}
    slots = sorted(forms, key=plural_key_sort_key) or [None]
    for key in slots:
        if key is None:
            sources = (entry.msgid,)
            text = get_entry_translation_text(entry)
            if not text:
                continue
        else:
            sources = plural_sources_for_slot(entry, key, len(slots))
            text = forms[key] or ""
        _, issue = check_slot(sources, text, form_issue, normalize=False)
        if not text.strip():
            issue = "empty translation"
        if not issue:
            continue
        if issue == "tags":
            code = "check.tag"
        elif "placeholder" in issue:
            code = "check.placeholder"
        elif issue == "mnemonic markers":
            code = "check.accelerator"
        elif issue == "empty translation" and key is not None:
            code = "check.plural"
        else:
            code = "check.other"
        location = f"plural slot {key}" if key is not None else "translation"
        issues.append(CheckIssue(
            code=code,
            message=f"Check {location} for {issue}.",
            severity="error",
            origin="deterministic",
            source_fragment=sources[0],
            translation_fragment=text,
        ))
    return issues


def parse_check_response(response_payload: Any) -> Dict[str, List[CheckIssue]]:
    """Normalize a provider response into issue lists keyed by item id."""
    parsed: Dict[str, List[CheckIssue]] = {}
    for item_id, item in indexed_response_rows(decode_model_response(response_payload), "results"):
        raw_issues = item.get("issues")
        if not isinstance(raw_issues, list):
            continue

        issues: List[CheckIssue] = []
        for raw_issue in raw_issues:
            issue = normalize_task_issue(
                raw_issue,
                allowed_codes=CHECK_ISSUE_CODES,
                default_code="check.other",
                allowed_severities=("error", "warning"),
                default_severity="warning",
                default_origin="model",
                legacy_code_builder=_build_legacy_check_issue_code,
            )
            if issue is not None:
                issues.append(issue)
        if len(issues) == len(raw_issues):
            parsed[item_id] = dedupe_issues(issues)

    return parsed


def dedupe_issues(issues: List[CheckIssue]) -> List[CheckIssue]:
    """Deduplicate normalized QA issues while preserving useful detail."""
    return dedupe_task_issues(issues)


def _build_legacy_check_issue_code(raw_issue: Dict[str, Any]) -> str:
    """Map legacy issue categories onto the current QA issue code set."""
    raw_category = str(raw_issue.get("category", "")).strip().lower().replace(" ", "_")
    if raw_category in CHECK_LEGACY_CATEGORY_TO_CODE:
        return CHECK_LEGACY_CATEGORY_TO_CODE[raw_category]
    prefixed = f"check.{raw_category}" if raw_category else ""
    if prefixed in CHECK_ISSUE_CODES:
        return prefixed
    return "check.other"


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Configure the standalone CLI for translation QA."""
    parser.description = "Check translated PO, XLIFF, or TS files using the configured provider"
    parser.add_argument("file", help="Input translated .po, .xlf/.xliff, or .ts file")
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
        rules_help="Optional translation rules/instructions file (auto: data/locales/<target-lang>/rules.md)",
        rules_str_help="Optional inline translation rules/instructions",
    )
    add_probe_argument(
        parser,
        help_text="Limit how many translated messages are sent for checking (testing only)",
    )
    parser.add_argument("--out", default=None, help="Output JSON path (default: <input>.translation-check.json)")
    parser.add_argument("--include-ok", action="store_true", help="Include entries with no issues in the output JSON")
    add_max_attempts_argument(parser)
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone parser for translation QA."""
    return build_task_parser(configure_parser)


def run_from_args(args: argparse.Namespace) -> None:
    """Execute translation QA from parsed CLI arguments."""
    model_name = resolve_provider_model(args.provider, args.model)

    if args.max_attempts <= 0:
        raise CliError("--max-attempts must be greater than 0")

    try:
        file_kind = detect_file_kind(args.file)
    except ValueError as e:
        raise CliError(str(e)) from e

    if file_kind not in (FileKind.PO, FileKind.XLIFF, FileKind.TS):
        raise CliError("the check command currently supports only .po, .xlf/.xliff, and .ts files")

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

    entries = load_entries_for_check(args.file, file_kind)
    try:
        review_entries = limit_review_entries(
            select_review_entries(entries),
            args.num_messages,
        )
    except ValueError as e:
        raise CliError(str(e)) from e

    total = len(review_entries)
    if total == 0:
        print(f"No translated {file_kind.value.upper()} entries found to review.")
        return

    try:
        batch_size, parallel_requests, limits_mode = normalize_limits(
            total_items=total,
            batch_size_arg=args.batch_size,
            parallel_arg=args.parallel_requests,
        )
    except ValueError as e:
        raise CliError(str(e)) from e

    all_batches = build_fixed_batches(review_entries, batch_size)
    out_path = args.out or build_check_output_path(args.file)
    config = build_check_generation_config(
        args.thinking_level,
        provider=provider,
        system_instruction=build_check_system_instruction(args.target_lang),
        project_rules=resource_context.project_rules,
        flex_mode=args.flex_mode,
        seed=args.seed,
    )

    print_startup_configuration(
        *model_configuration(
            provider, model_name, flex_mode=args.flex_mode, thinking_level=args.thinking_level,
            seed=args.seed, parallel_requests=parallel_requests, batch_size=batch_size, limits_mode=limits_mode,
        ),
        ("Glossary source", resource_context.glossary_source),
        ("Scoped vocabulary entries", len(vocabulary)),
        ("Rules source", resource_context.rules_source or "none"),
        ("Probe limit", args.num_messages if args.num_messages is not None else "none"),
        ("Total translated entries", total),
        ("Total batches", len(all_batches)),
    )

    async def run_checks() -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        completed = 0
        issue_count = 0
        base_index = 0
        batch_start_indices: Dict[int, int] = {}
        for idx, batch in enumerate(all_batches):
            batch_start_indices[idx] = base_index
            base_index += len(batch)

        def build_contents(messages: Messages, _retry: bool) -> Any:
            return build_check_request_contents(
                messages=messages,
                source_lang=args.source_lang,
                target_lang=args.target_lang,
                vocabulary=None,
                translation_rules=None,
                provider=provider,
            )

        def on_batch_completed(
            batch_index: int,
            batch: List[UnifiedEntry],
            model_issues_by_id: Dict[str, List[CheckIssue]],
        ) -> None:
            nonlocal completed, issue_count
            start_index = batch_start_indices[batch_index]

            for i, entry in enumerate(batch):
                item_id = str(i)
                issues = dedupe_issues(model_issues_by_id.get(item_id, []) + build_deterministic_issues(entry))
                reviewed = item_id in model_issues_by_id
                if reviewed and not issues and not args.include_ok:
                    continue

                result_payload = {
                    "entry_index": start_index + i,
                    "msgctxt": str(getattr(entry, "msgctxt", "") or ""),
                    "source": build_entry_source_text(entry),
                    "translation": get_entry_translation_text(entry),
                    "translation_plural_forms": get_translation_plural_forms(entry),
                    "flags": list(getattr(entry, "flags", []) or []),
                    "verdict": ("issues" if issues else "ok") if reviewed else "unreviewed",
                    "issues": [
                        serialize_task_issue(
                            issue,
                            include_origin=True,
                            include_fragments=True,
                        )
                        for issue in issues
                    ],
                }
                results.append(result_payload)
                issue_count += len(issues)

            completed += 1
            print(
                f"Progress: completed batches {completed}/{len(all_batches)} "
                f"(latest: {batch_index + 1}/{len(all_batches)}), "
                f"reported issues: {issue_count}"
            )

        await run_model_batches(
            batches=all_batches,
            parallel_requests=parallel_requests,
            provider=provider,
            client=client,
            model=model_name,
            config=config,
            max_attempts=args.max_attempts,
            build_message=build_check_message_payload,
            vocabulary=vocabulary,
            build_contents=build_contents,
            parse_response=parse_check_response,
            on_batch_completed=on_batch_completed,
            label="check batch",
            retries=retry_missing,
            retry_max_attempts=min(3, args.max_attempts),
        )

        results.sort(key=lambda item: int(item["entry_index"]))
        return results

    try:
        results = asyncio.run(run_checks())
    except RuntimeError as e:
        raise CliError(str(e)) from e

    unreviewed = sum(item["verdict"] == "unreviewed" for item in results)
    reviewed_with_issues = sum(item["verdict"] == "issues" for item in results)
    payload = {
        "source_file": args.file,
        "output_file": out_path,
        "provider": provider.name,
        "model": model_name,
        "source_lang": args.source_lang,
        "target_lang": args.target_lang,
        "glossary_source": resource_context.glossary_source,
        "rules_source": resource_context.rules_source or "none",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "probe_limit": args.num_messages,
        "total_entries_checked": total,
        "entries_with_issues": sum(1 for item in results if item["issues"]),
        "unreviewed_entries": unreviewed,
        "model_reviewed_entries": total - unreviewed,
        "clean_entries": total - unreviewed - reviewed_with_issues,
        "issue_count": sum(len(item["issues"]) for item in results),
        "results": results,
    }

    write_json_report(out_path, payload)

    print("\nTranslation QA complete.")
    if unreviewed:
        print(f"Warning: {unreviewed} entries have no valid model review after retry.")
    print(f"Saved report: {out_path}")
    print(f"Entries with issues: {payload['entries_with_issues']} / {total}")
    print(f"Total issues: {payload['issue_count']}")


def main(argv: list[str] | None = None) -> None:
    """Run the translation QA CLI."""
    run_task_main(
        configure_parser_fn=configure_parser,
        run_from_args_fn=run_from_args,
        argv=argv,
    )


if __name__ == "__main__":
    main()
