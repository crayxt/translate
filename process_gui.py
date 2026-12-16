#!/usr/bin/env python3

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from types import SimpleNamespace
from typing import TextIO

from core.cli_errors import CliError
from core.formats import FileKind, detect_file_kind
from core.providers import (
    DEFAULT_PROVIDER as DEFAULT_PROVIDER_SPEC,
    DEFAULT_PROVIDER_NAME,
    SUPPORTED_TRANSLATION_PROVIDERS,
    get_translation_provider,
)
from core.resources import detect_default_text_resource
from core.runtime import DEFAULT_BATCH_SIZE, DEFAULT_PARALLEL_REQUESTS
from core.task_cli import (
    DEFAULT_GEMINI_BACKEND,
    GEMINI_BACKEND_CHOICES,
    apply_provider_environment_from_args,
    resolve_provider_model,
)
from core.term_extraction import validate_max_length
from tasks import check_translations as check_task
from tasks import extract_terms as extract_task
from tasks import extract_terms_local as extract_local_task
from tasks import revise_translations as revise_task
from tasks import translate as translate_task


DEFAULT_SOURCE_LANG = "en"
DEFAULT_TARGET_LANG = ""
DEFAULT_PROVIDER = DEFAULT_PROVIDER_NAME
SUPPORTED_PROVIDER_CHOICES = tuple(sorted(SUPPORTED_TRANSLATION_PROVIDERS))
DEFAULT_MODEL = DEFAULT_PROVIDER_SPEC.default_model
DEFAULT_BATCH_SIZE_TEXT = str(DEFAULT_BATCH_SIZE)
DEFAULT_PARALLEL_REQUESTS_TEXT = str(DEFAULT_PARALLEL_REQUESTS)
THINKING_LEVEL_CHOICES = ("", "minimal", "low", "medium", "high")
EXTRACT_MODE_CHOICES = ("missing", "all")
EXTRACT_OUTPUT_CHOICES = ("po", "json")
LOCAL_EXTRACT_MAX_LENGTH_CHOICES = ("1", "2", "3")
PROGRESS_PERCENT_RE = re.compile(r"Progress:\s*(?P<pct>\d+(?:\.\d+)?)%")
BATCH_PROGRESS_RE = re.compile(r"Progress:\s*completed batches\s+(?P<done>\d+)/(?P<total>\d+)")

TRANSLATABLE_FILETYPES = [
    ("Translatable files", "*.po *.xlf *.xliff *.ts *.resx *.strings *.txt *.xml"),
    ("PO files", "*.po"),
    ("XLIFF files", "*.xlf *.xliff"),
    ("Qt TS files", "*.ts"),
    ("RESX files", "*.resx"),
    ("Apple strings files", "*.strings"),
    ("Plain text files", "*.txt"),
    ("Android XML files", "*.xml"),
    ("All files", "*.*"),
]
GLOSSARY_FILETYPES = [
    ("Glossary files", "*.po *.tbx"),
    ("PO files", "*.po"),
    ("TBX files", "*.tbx"),
    ("All files", "*.*"),
]
RULES_FILETYPES = [("Markdown files", "*.md"), ("Text files", "*.txt"), ("All files", "*.*")]
CHECK_FILETYPES = [
    ("Checkable files", "*.po *.xlf *.xliff *.ts"),
    ("PO files", "*.po"),
    ("XLIFF files", "*.xlf *.xliff"),
    ("Qt TS files", "*.ts"),
    ("All files", "*.*"),
]
LOCAL_EXTRACT_FILETYPES = [
    ("Supported local extract files", "*.po *.xlf *.xliff *.ts *.resx *.strings *.txt *.xml *.json"),
    ("Translatable files", "*.po *.xlf *.xliff *.ts *.resx *.strings *.txt *.xml"),
    ("XLIFF files", "*.xlf *.xliff"),
    ("Android XML files", "*.xml"),
    ("JSON files", "*.json"),
    ("All files", "*.*"),
]
LOCAL_EXTRACT_SOURCE_FILETYPES = [
    ("Supported local extract files", "*.po *.xlf *.xliff *.ts *.resx *.strings *.txt *.xml"),
    ("Translatable files", "*.po *.xlf *.xliff *.ts *.resx *.strings *.txt *.xml"),
    ("XLIFF files", "*.xlf *.xliff"),
    ("Android XML files", "*.xml"),
    ("All files", "*.*"),
]
GLOSSARY_SOURCE_FILETYPES = [("Glossary source files", "*.jsonl"), ("All files", "*.*")]
JSON_FILETYPES = [("JSON files", "*.json"), ("All files", "*.*")]
LOG_DIR_NAME = "logs"
CLIPBOARD_WIDGET_CLASSES = frozenset({"Entry", "TEntry", "Text", "Combobox", "TCombobox"})
READONLY_STATES = frozenset({"disabled", "readonly"})


@dataclass(slots=True)
class BaseLlmGuiConfig:
    input_file: str = ""
    source_lang: str = DEFAULT_SOURCE_LANG
    target_lang: str = DEFAULT_TARGET_LANG
    provider: str = DEFAULT_PROVIDER
    gemini_backend: str = DEFAULT_GEMINI_BACKEND
    google_cloud_location: str = "global"
    model: str = DEFAULT_MODEL
    thinking_level: str = ""
    seed: str = ""
    batch_size: str = DEFAULT_BATCH_SIZE_TEXT
    parallel_requests: str = DEFAULT_PARALLEL_REQUESTS_TEXT
    glossary_path: str = ""
    api_key: str = ""
    flex_mode: bool = False


@dataclass(slots=True)
class ProcessGuiConfig(BaseLlmGuiConfig):
    input_files: tuple[str, ...] = ()
    source_file: str = ""
    batch_size: str = str(translate_task.TRANSLATE_BATCH_SIZE)
    parallel_requests: str = str(translate_task.TRANSLATE_PARALLEL_REQUESTS)
    rules_path: str = ""
    rules_str: str = ""
    translation_scope: str = translate_task.DEFAULT_TRANSLATION_SCOPE
    warnings_report: bool = False


@dataclass(slots=True)
class ExtractGuiConfig(BaseLlmGuiConfig):
    rules_path: str = ""
    rules_str: str = ""
    mode: str = "missing"
    out_format: str = "po"
    out_path: str = ""
    max_terms_per_batch: str = "80"
    max_attempts: str = "5"


@dataclass(slots=True)
class CheckGuiConfig(BaseLlmGuiConfig):
    rules_path: str = ""
    rules_str: str = ""
    num_messages: str = ""
    out_path: str = ""
    include_ok: bool = False
    max_attempts: str = "5"


@dataclass(slots=True)
class LocalExtractGuiConfig:
    input_file: str = ""
    source_lang: str = DEFAULT_SOURCE_LANG
    glossary_source_path: str = ""
    mode: str = "missing"
    max_length: str = "1"
    out_path: str = ""
    include_rejected: bool = False
    to_po: bool = False
    also_po: bool = False
    include_borderline: bool = False


@dataclass(slots=True)
class ReviseGuiConfig(BaseLlmGuiConfig):
    source_file: str = ""
    rules_path: str = ""
    rules_str: str = ""
    instruction: str = ""
    num_messages: str = ""
    out_path: str = ""
    max_attempts: str = "5"
    in_place: bool = False
    dry_run: bool = False


def _clean(value: str) -> str:
    return str(value or "").strip()


def _clamp_percent(value: float) -> float:
    return max(0.0, min(100.0, float(value)))


def widget_supports_clipboard(widget_class: str) -> bool:
    return str(widget_class or "") in CLIPBOARD_WIDGET_CLASSES


def widget_is_editable(widget_class: str, state: str) -> bool:
    return widget_supports_clipboard(widget_class) and str(state or "") not in READONLY_STATES


def path_exists_as_file_or_dir(path: str) -> bool:
    cleaned = _clean(path)
    return bool(cleaned) and (os.path.isfile(cleaned) or os.path.isdir(cleaned))


def _validate_int(value: str, flag_name: str, *, min_value: int = 1) -> str | None:
    cleaned = _clean(value)
    if not cleaned:
        return None
    try:
        parsed = int(cleaned)
    except ValueError as exc:
        raise ValueError(f"{flag_name} must be a whole number.") from exc
    if min_value == 1 and parsed <= 0:
        raise ValueError(f"{flag_name} must be greater than 0.")
    if parsed < min_value:
        raise ValueError(f"{flag_name} must be {min_value} or greater.")
    return str(parsed)


def _validate_choice(value: str, choices: tuple[str, ...], flag_name: str) -> None:
    cleaned = _clean(value)
    if cleaned and cleaned not in choices:
        valid = ", ".join(choice for choice in choices if choice)
        raise ValueError(f"{flag_name} must be one of: {valid}.")


def _check_int_fields(errors: list[str], *fields: tuple[str, str], min_value: int = 1) -> None:
    for label, value in fields:
        try:
            _validate_int(value, label, min_value=min_value)
        except ValueError as exc:
            errors.append(str(exc))


def _check_choices(errors: list[str], *fields: tuple[str, tuple[str, ...], str]) -> None:
    for value, choices, label in fields:
        try:
            _validate_choice(value, choices, label)
        except ValueError as exc:
            errors.append(str(exc))


def build_resource_root(base_dir: str | None = None) -> str:
    return os.path.abspath(base_dir or os.path.dirname(__file__))


def build_script_path(script_name: str, base_dir: str | None = None) -> str:
    return os.path.join(build_resource_root(base_dir), script_name)


def build_cli_script_path(base_dir: str | None = None) -> str:
    return build_script_path("translate_cli.py", base_dir=base_dir)


def _sanitize_log_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(value or "").strip()).strip("._-") or "run"


def build_log_dir(base_dir: str | None = None) -> str:
    return os.path.join(build_resource_root(base_dir), LOG_DIR_NAME)


def build_run_log_path(
    tool_key: str,
    input_file: str,
    base_dir: str | None = None,
    now: datetime | None = None,
) -> str:
    timestamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    input_stem = os.path.splitext(os.path.basename(_clean(input_file)))[0]
    filename = f"{_sanitize_log_name(tool_key)}-{_sanitize_log_name(input_stem)}-{timestamp}.log"
    return os.path.join(build_log_dir(base_dir), filename)


def detect_default_resource_path(
    prefix: str,
    extension: str,
    target_lang: str,
    base_dir: str | None = None,
) -> str:
    return (
        detect_default_text_resource(
            prefix,
            extension,
            target_lang,
            base_dir=build_resource_root(base_dir),
            allow_directory=prefix == "glossary",
        )
        or ""
    )


def detect_default_resource_paths(target_lang: str, base_dir: str | None = None) -> tuple[str, str]:
    return (
        detect_default_resource_path("glossary", "po", target_lang, base_dir=base_dir),
        detect_default_resource_path("rules", "md", target_lang, base_dir=base_dir),
    )


def detect_default_glossary_source_path(base_dir: str | None = None) -> str:
    resolved = os.path.join(build_resource_root(base_dir), extract_local_task.DEFAULT_LOCAL_GLOSSARY_PATH)
    return resolved if os.path.isfile(resolved) else ""


def build_system_prompt_preview(tool_key: str, target_lang: str) -> str:
    normalized_tool = _clean(tool_key).lower()
    resolved_target_lang = _clean(target_lang)
    if normalized_tool in {"process", "translate"}:
        return translate_task.build_translation_system_instruction(resolved_target_lang)
    if normalized_tool == "extract":
        return extract_task.build_term_system_instruction(resolved_target_lang)
    if normalized_tool == "extract_local":
        return (
            "No model system prompt is used for this task.\n\n"
            "Local term discovery runs deterministic source-side extraction using:\n"
            "- core/term_extraction.py for normalization, tokenization, filtering, evidence collection, and scoring\n"
            "- core/term_handoff.py for JSON report shaping and JSON-to-PO conversion\n"
            "- data/extract/... resource files for stopwords, low-value words, allowlists, and excluded terms\n"
            "- the canonical glossary source JSONL to filter already-known terms in missing mode\n\n"
            "The task can scan one source file or a whole source directory tree.\n"
            "It can also convert a local extraction JSON report into a translation-ready PO glossary handoff."
        )
    if normalized_tool == "check":
        return check_task.build_check_system_instruction(resolved_target_lang)
    if normalized_tool == "revise":
        return revise_task.build_revision_system_instruction(resolved_target_lang)
    return "System prompt preview unavailable."


def choose_resource_field_value(
    current_value: str,
    previous_auto_value: str,
    new_auto_value: str,
    force: bool = False,
) -> tuple[str, str]:
    cleaned_current = _clean(current_value)
    cleaned_previous = _clean(previous_auto_value)
    cleaned_new = _clean(new_auto_value)
    if force or not cleaned_current or cleaned_current == cleaned_previous:
        return cleaned_new, cleaned_new
    return cleaned_current, cleaned_previous


def read_text_file_or_empty(path: str) -> str:
    cleaned = _clean(path)
    if not cleaned or not os.path.isfile(cleaned):
        return ""
    with open(cleaned, "r", encoding="utf-8", errors="replace") as handle:
        return handle.read()


def parse_progress_percent(line: str) -> float | None:
    text = str(line or "").strip()
    if not text:
        return None
    if match := PROGRESS_PERCENT_RE.search(text):
        return _clamp_percent(float(match.group("pct")))
    if match := BATCH_PROGRESS_RE.search(text):
        total = int(match.group("total"))
        return _clamp_percent((int(match.group("done")) / total) * 100.0) if total > 0 else None
    return 100.0 if text.endswith(" complete.") else None


def summarize_input_files(file_paths: list[str] | tuple[str, ...]) -> str:
    cleaned = [_clean(p) for p in file_paths if _clean(p)]
    if not cleaned:
        return ""
    return cleaned[0] if len(cleaned) == 1 else f"{cleaned[0]} (+{len(cleaned) - 1} more)"


def summarize_recursive_input_folder(folder_path: str, file_count: int) -> str:
    cleaned = _clean(folder_path)
    if not cleaned:
        return ""
    return f"{cleaned} ({file_count} recursive {'file' if file_count == 1 else 'files'})"


def get_local_extract_file_dialog_config(to_po_mode: bool) -> tuple[str, list[tuple[str, str]]]:
    if to_po_mode:
        return "Select local extraction JSON file", JSON_FILETYPES
    return "Select source file for local extraction", LOCAL_EXTRACT_SOURCE_FILETYPES


def resolve_process_input_files(config: ProcessGuiConfig) -> list[str]:
    explicit = [_clean(p) for p in config.input_files if _clean(p)]
    if explicit:
        return explicit
    cleaned = _clean(config.input_file)
    return [cleaned] if cleaned else []


def _detect_file_kind_or_none(input_file: str) -> FileKind | None:
    cleaned = _clean(input_file)
    if not cleaned:
        return None
    try:
        return detect_file_kind(cleaned)
    except ValueError:
        return None


def translation_requires_source_file(input_files: list[str] | tuple[str, ...]) -> bool:
    return len(input_files) == 1 and _detect_file_kind_or_none(input_files[0]) == FileKind.ANDROID_XML


def revision_requires_source_file(input_file: str) -> bool:
    return _detect_file_kind_or_none(input_file) in (
        FileKind.ANDROID_XML,
        FileKind.STRINGS,
        FileKind.RESX,
        FileKind.TXT,
    )


def _validate_llm_config(
    config: BaseLlmGuiConfig,
    *,
    environ: dict[str, str] | None = None,
    input_files: list[str] | None = None,
    rules_path: str = "",
    allow_input_directories: bool = False,
    require_api_key: bool = True,
) -> list[str]:
    env = environ if environ is not None else os.environ
    errors: list[str] = []

    cleaned_input = _clean(config.input_file)
    cleaned_files = [_clean(p) for p in (input_files or []) if _clean(p)]
    cleaned_provider = _clean(config.provider)
    cleaned_backend = _clean(config.gemini_backend).lower()
    cleaned_location = _clean(config.google_cloud_location)
    cleaned_glossary = _clean(config.glossary_path)
    cleaned_rules = _clean(rules_path)

    def check_input_path(path: str) -> None:
        if allow_input_directories:
            if not path_exists_as_file_or_dir(path):
                errors.append(f"Input file or directory does not exist: {path}")
        elif not os.path.isfile(path):
            errors.append(f"Input file does not exist: {path}")

    if cleaned_files:
        for path in cleaned_files:
            check_input_path(path)
    elif not cleaned_input:
        errors.append("Input file is required.")
    else:
        check_input_path(cleaned_input)

    if not _clean(config.source_lang):
        errors.append("Source language is required.")
    if not _clean(config.target_lang):
        errors.append("Target language is required.")

    provider_spec = None
    if not cleaned_provider:
        errors.append("Provider is required.")
    else:
        try:
            provider_spec = get_translation_provider(cleaned_provider)
        except CliError as exc:
            errors.append(str(exc))

    if cleaned_provider == "gemini":
        _check_choices(errors, (cleaned_backend, GEMINI_BACKEND_CHOICES, "Gemini backend"))
        if cleaned_location and cleaned_location.lower() != "global":
            if cleaned_backend == "vertex":
                errors.append("Gemini Vertex API-key mode currently supports only the global endpoint.")
            else:
                errors.append("Set Gemini backend to 'vertex' to use a custom Google Cloud location.")

    _check_choices(errors, (config.thinking_level, THINKING_LEVEL_CHOICES, "Thinking level"))
    _check_int_fields(errors, ("Batch size", config.batch_size), ("Parallel requests", config.parallel_requests))
    _check_int_fields(errors, ("Seed", config.seed), min_value=0)

    if cleaned_glossary and not path_exists_as_file_or_dir(cleaned_glossary):
        errors.append(f"Glossary file or directory does not exist: {cleaned_glossary}")
    if cleaned_rules and not os.path.isfile(cleaned_rules):
        errors.append(f"Rules file does not exist: {cleaned_rules}")

    if require_api_key and provider_spec is not None and provider_spec.api_key_env:
        if not _clean(config.api_key) and not env.get(provider_spec.api_key_env):
            errors.append(
                f"{provider_spec.api_key_env} is not set. Provide an API key in the GUI or the environment."
            )
    return errors


def _validate_source_file(
    errors: list[str],
    source_file: str,
    *,
    required: bool,
    required_message: str,
) -> str:
    cleaned = _clean(source_file)
    if required:
        if not cleaned:
            errors.append(required_message)
        elif not os.path.isfile(cleaned):
            errors.append(f"Source file does not exist: {cleaned}")
    elif cleaned and not os.path.isfile(cleaned):
        errors.append(f"Source file does not exist: {cleaned}")
    return cleaned


def validate_process_gui_config(
    config: ProcessGuiConfig,
    environ: dict[str, str] | None = None,
    *,
    require_api_key: bool = True,
) -> list[str]:
    input_files = resolve_process_input_files(config)
    errors = _validate_llm_config(
        config,
        environ=environ,
        input_files=input_files,
        rules_path=config.rules_path,
        allow_input_directories=True,
        require_api_key=require_api_key,
    )
    scope = _clean(config.translation_scope).lower() or translate_task.DEFAULT_TRANSLATION_SCOPE
    _check_choices(errors, (scope, translate_task.TRANSLATION_SCOPE_CHOICES, "Translate scope"))
    cleaned_source = _validate_source_file(
        errors,
        config.source_file,
        required=translation_requires_source_file(input_files),
        required_message="Source file is required for Android .xml translation runs.",
    )
    if not any(msg.startswith("Source file ") for msg in errors):
        try:
            translate_task.validate_translation_files(input_files, source_file=cleaned_source or None)
        except ValueError as exc:
            errors.append(str(exc))
    return errors


def validate_extract_gui_config(
    config: ExtractGuiConfig,
    environ: dict[str, str] | None = None,
) -> list[str]:
    errors = _validate_llm_config(config, environ=environ, rules_path=config.rules_path)
    _check_choices(
        errors,
        (config.mode, EXTRACT_MODE_CHOICES, "Mode"),
        (config.out_format, EXTRACT_OUTPUT_CHOICES, "Output format"),
    )
    _check_int_fields(
        errors,
        ("Max terms per batch", config.max_terms_per_batch),
        ("Max attempts", config.max_attempts),
    )
    return errors


def validate_local_extract_gui_config(config: LocalExtractGuiConfig) -> list[str]:
    errors: list[str] = []
    cleaned_input = _clean(config.input_file)
    cleaned_glossary_source = _clean(config.glossary_source_path)
    cleaned_out = _clean(config.out_path)

    if not cleaned_input:
        errors.append("Input file is required.")
    elif config.to_po:
        if not os.path.isfile(cleaned_input):
            errors.append(f"Input file does not exist: {cleaned_input}")
    elif not path_exists_as_file_or_dir(cleaned_input):
        errors.append(f"Input file or directory does not exist: {cleaned_input}")

    if not config.to_po:
        if not _clean(config.source_lang):
            errors.append("Source language is required.")
        _check_choices(errors, (_clean(config.mode), EXTRACT_MODE_CHOICES, "Mode"))
        try:
            validate_max_length(int(_clean(config.max_length)))
        except ValueError:
            errors.append("Max length must be 1, 2, or 3.")
        if cleaned_glossary_source and not os.path.isfile(cleaned_glossary_source):
            errors.append(f"Glossary source file does not exist: {cleaned_glossary_source}")
        if cleaned_out and not cleaned_out.lower().endswith(".json"):
            errors.append("Local extraction output path should end with .json.")
    else:
        if config.also_po:
            errors.append("JSON to PO mode cannot also request one-shot PO output.")
        if cleaned_input and not cleaned_input.lower().endswith(".json"):
            errors.append("JSON to PO mode requires a .json input file.")
        if cleaned_out and not cleaned_out.lower().endswith(".po"):
            errors.append("PO output path should end with .po in JSON to PO mode.")
    return errors


def validate_check_gui_config(
    config: CheckGuiConfig,
    environ: dict[str, str] | None = None,
) -> list[str]:
    errors = _validate_llm_config(config, environ=environ, rules_path=config.rules_path)
    _check_int_fields(
        errors,
        ("Probe / num messages", config.num_messages),
        ("Max attempts", config.max_attempts),
    )
    return errors


def validate_revise_gui_config(
    config: ReviseGuiConfig,
    environ: dict[str, str] | None = None,
) -> list[str]:
    errors = _validate_llm_config(config, environ=environ, rules_path=config.rules_path)
    if _clean(config.input_file) and _detect_file_kind_or_none(config.input_file) is None:
        errors.append(
            "Input file must be a supported .po, .xlf/.xliff, .ts, .resx, .strings, .txt, or Android .xml file."
        )
    _validate_source_file(
        errors,
        config.source_file,
        required=revision_requires_source_file(config.input_file),
        required_message="Source file is required for Android .xml, .strings, .resx, and .txt revision runs.",
    )
    if not _clean(config.instruction):
        errors.append("Instruction is required.")
    _check_int_fields(
        errors,
        ("Probe / num messages", config.num_messages),
        ("Max attempts", config.max_attempts),
    )
    if _clean(config.out_path) and config.in_place:
        errors.append("Output path and in-place mode cannot be used together.")
    return errors


def _start_cli_command(
    subcommand: str,
    *positional: str,
    errors: list[str],
    python_executable: str | None,
    script_path: str | None,
) -> list[str]:
    if errors:
        raise ValueError("\n".join(errors))
    resolved_script = os.path.abspath(script_path or build_cli_script_path())
    if not os.path.isfile(resolved_script):
        raise ValueError(f"translate_cli.py not found at: {resolved_script}")
    return [python_executable or sys.executable, "-u", resolved_script, subcommand, *positional]


def _append_opt(command: list[str], flag: str, value: str | None) -> None:
    if value:
        command.extend([flag, value])


def _append_common_llm_args(command: list[str], config: BaseLlmGuiConfig) -> None:
    provider_name = _clean(config.provider) or DEFAULT_PROVIDER
    model_name = resolve_provider_model(provider_name, _clean(config.model) or None)
    command.extend(
        [
            "--source-lang",
            _clean(config.source_lang),
            "--target-lang",
            _clean(config.target_lang),
            "--provider",
            provider_name,
            "--model",
            model_name,
        ]
    )
    _append_opt(command, "--thinking-level", _clean(config.thinking_level))

    try:
        provider_spec = get_translation_provider(provider_name)
    except CliError:
        provider_spec = None

    seed_value = _validate_int(config.seed, "Seed", min_value=0)
    if seed_value and getattr(provider_spec, "supports_seed", False):
        command.extend(["--seed", seed_value])
    if provider_name == "gemini":
        backend = _clean(config.gemini_backend).lower() or DEFAULT_GEMINI_BACKEND
        if backend not in GEMINI_BACKEND_CHOICES:
            backend = DEFAULT_GEMINI_BACKEND
        command.extend(["--gemini-backend", backend])
        if backend == "vertex":
            _append_opt(command, "--google-cloud-location", _clean(config.google_cloud_location))
    if config.flex_mode and getattr(provider_spec, "supports_flex_mode", False):
        command.append("--flex")

    _append_opt(command, "--batch-size", _validate_int(config.batch_size, "Batch size"))
    _append_opt(command, "--parallel-requests", _validate_int(config.parallel_requests, "Parallel requests"))
    _append_opt(command, "--glossary", _clean(config.glossary_path))


def _append_rules_args(command: list[str], rules_path: str, rules_str: str) -> None:
    _append_opt(command, "--rules", _clean(rules_path))
    _append_opt(command, "--rules-str", _clean(rules_str))


def build_default_debug_request_filename(config: ProcessGuiConfig) -> str:
    provider_name = _sanitize_log_name(_clean(config.provider) or DEFAULT_PROVIDER)
    input_files = resolve_process_input_files(config)
    if len(input_files) == 1:
        stem = _sanitize_log_name(os.path.splitext(os.path.basename(input_files[0]))[0])
        if stem and stem != "run":
            return f"{stem}.{provider_name}.debug-request.json"
    return f"translate.{provider_name}.debug-request.json"


def build_process_command(
    config: ProcessGuiConfig,
    python_executable: str | None = None,
    script_path: str | None = None,
    *,
    dump_request_path: str | None = None,
) -> list[str]:
    cleaned_dump_path = _clean(dump_request_path or "")
    command = _start_cli_command(
        "translate",
        *resolve_process_input_files(config),
        errors=validate_process_gui_config(config, require_api_key=not cleaned_dump_path),
        python_executable=python_executable,
        script_path=script_path,
    )
    _append_common_llm_args(command, config)
    _append_rules_args(command, config.rules_path, config.rules_str)
    _append_opt(command, "--source-file", _clean(config.source_file))
    scope = _clean(config.translation_scope).lower() or translate_task.DEFAULT_TRANSLATION_SCOPE
    if scope != translate_task.DEFAULT_TRANSLATION_SCOPE:
        command.extend(["--translation-scope", scope])
    if config.warnings_report and not cleaned_dump_path:
        command.append("--warnings-report")
    _append_opt(command, "--dump-request", cleaned_dump_path)
    return command


def build_extract_command(
    config: ExtractGuiConfig,
    python_executable: str | None = None,
    script_path: str | None = None,
) -> list[str]:
    command = _start_cli_command(
        "extract-terms",
        _clean(config.input_file),
        errors=validate_extract_gui_config(config),
        python_executable=python_executable,
        script_path=script_path,
    )
    _append_common_llm_args(command, config)
    _append_rules_args(command, config.rules_path, config.rules_str)
    command.extend(["--mode", _clean(config.mode) or "missing", "--out-format", _clean(config.out_format) or "po"])
    _append_opt(command, "--out", _clean(config.out_path))
    command.extend(
        [
            "--max-terms-per-batch",
            _validate_int(config.max_terms_per_batch, "Max terms per batch") or "80",
            "--max-attempts",
            _validate_int(config.max_attempts, "Max attempts") or "5",
        ]
    )
    return command


def build_local_extract_command(
    config: LocalExtractGuiConfig,
    python_executable: str | None = None,
    script_path: str | None = None,
) -> list[str]:
    command = _start_cli_command(
        "extract-terms-local",
        _clean(config.input_file),
        errors=validate_local_extract_gui_config(config),
        python_executable=python_executable,
        script_path=script_path,
    )
    if config.to_po:
        command.append("--to-po")
        if config.include_borderline:
            command.append("--include-borderline")
    else:
        command.extend(
            [
                "--source-lang",
                _clean(config.source_lang),
                "--mode",
                _clean(config.mode) or "missing",
                "--max-length",
                _clean(config.max_length) or "1",
            ]
        )
        _append_opt(command, "--glossary-source", _clean(config.glossary_source_path))
        if config.include_rejected:
            command.append("--include-rejected")
        if config.also_po:
            command.append("--also-po")
            if config.include_borderline:
                command.append("--include-borderline")
    _append_opt(command, "--out", _clean(config.out_path))
    return command


def build_check_command(
    config: CheckGuiConfig,
    python_executable: str | None = None,
    script_path: str | None = None,
) -> list[str]:
    command = _start_cli_command(
        "check",
        _clean(config.input_file),
        errors=validate_check_gui_config(config),
        python_executable=python_executable,
        script_path=script_path,
    )
    _append_common_llm_args(command, config)
    _append_rules_args(command, config.rules_path, config.rules_str)
    _append_opt(command, "--probe", _validate_int(config.num_messages, "Probe / num messages"))
    _append_opt(command, "--out", _clean(config.out_path))
    if config.include_ok:
        command.append("--include-ok")
    command.extend(["--max-attempts", _validate_int(config.max_attempts, "Max attempts") or "5"])
    return command


def build_revise_command(
    config: ReviseGuiConfig,
    python_executable: str | None = None,
    script_path: str | None = None,
) -> list[str]:
    command = _start_cli_command(
        "revise",
        _clean(config.input_file),
        "--instruction",
        _clean(config.instruction),
        errors=validate_revise_gui_config(config),
        python_executable=python_executable,
        script_path=script_path,
    )
    _append_common_llm_args(command, config)
    _append_opt(command, "--source-file", _clean(config.source_file))
    _append_rules_args(command, config.rules_path, config.rules_str)
    _append_opt(command, "--probe", _validate_int(config.num_messages, "Probe / num messages"))
    _append_opt(command, "--out", _clean(config.out_path))
    if config.in_place:
        command.append("--in-place")
    if config.dry_run:
        command.append("--dry-run")
    command.extend(["--max-attempts", _validate_int(config.max_attempts, "Max attempts") or "5"])
    return command


def build_script_env(
    api_key: str,
    provider: str = DEFAULT_PROVIDER,
    gemini_backend: str = DEFAULT_GEMINI_BACKEND,
    google_cloud_location: str = "global",
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    env = dict(base_env if base_env is not None else os.environ)
    cleaned_key = _clean(api_key)
    provider_spec = get_translation_provider(provider)
    if cleaned_key and provider_spec.api_key_env:
        env[provider_spec.api_key_env] = cleaned_key
    apply_provider_environment_from_args(
        SimpleNamespace(
            provider=provider,
            gemini_backend=gemini_backend,
            google_cloud_location=google_cloud_location,
        ),
        environ=env,
    )
    return env


def build_process_env(config: ProcessGuiConfig, base_env: dict[str, str] | None = None) -> dict[str, str]:
    return build_script_env(
        config.api_key,
        provider=config.provider,
        gemini_backend=config.gemini_backend,
        google_cloud_location=config.google_cloud_location,
        base_env=base_env,
    )


def describe_provider_environment(provider: str, env: dict[str, str]) -> str | None:
    if _clean(provider).lower() != "gemini":
        return None
    vertex_value = str(env.get("GOOGLE_GENAI_USE_VERTEXAI", "")).strip().lower()
    backend = "vertex" if vertex_value in {"1", "true", "yes", "on"} else "studio"
    return f"Gemini backend env: {backend} (GOOGLE_GENAI_USE_VERTEXAI={vertex_value or '<unset>'})"


def _set_readonly_text(widget: ScrolledText | None, content: str) -> None:
    if widget is None:
        return
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", content)
    widget.see("1.0")
    widget.configure(state="disabled")


class BaseToolTab(ttk.Frame):
    def __init__(
        self,
        app: "ProcessGuiApp",
        notebook: ttk.Notebook,
        *,
        tool_key: str,
        title: str,
        script_name: str,
        input_filetypes: list[tuple[str, str]],
        supports_glossary: bool = True,
        supports_rules: bool = False,
        show_target_lang: bool = True,
        input_label: str = "Input file",
        supports_provider_controls: bool = True,
        preview_label: str = "System prompt",
    ) -> None:
        super().__init__(notebook)
        self.app = app
        self.tool_key = tool_key
        self.title = title
        self.script_name = script_name
        self.input_filetypes = input_filetypes
        self.supports_glossary = supports_glossary
        self.supports_rules = supports_rules
        self.show_target_lang = show_target_lang
        self.input_label = input_label
        self.supports_provider_controls = supports_provider_controls
        self.preview_label = preview_label
        self.resource_root = app.resource_root
        self._auto_glossary_path = ""
        self._auto_rules_path = ""
        self._auto_model = DEFAULT_MODEL
        self.api_key_var = app.api_key_var
        self.provider_var = app.provider_var
        self.gemini_backend_var = app.gemini_backend_var
        self.google_cloud_location_var = app.google_cloud_location_var
        self.thinking_level_var = app.thinking_level_var
        self.seed_var = app.seed_var
        self.flex_mode_var = app.flex_mode_var

        self.input_file_var = tk.StringVar()
        self.source_lang_var = tk.StringVar(value=DEFAULT_SOURCE_LANG)
        self.target_lang_var = tk.StringVar(value=DEFAULT_TARGET_LANG)
        self.model_var = tk.StringVar(value=DEFAULT_MODEL)
        self.batch_size_var = tk.StringVar(
            value=str(translate_task.TRANSLATE_BATCH_SIZE) if tool_key == "process" else DEFAULT_BATCH_SIZE_TEXT
        )
        self.parallel_requests_var = tk.StringVar(
            value=str(translate_task.TRANSLATE_PARALLEL_REQUESTS)
            if tool_key == "process"
            else DEFAULT_PARALLEL_REQUESTS_TEXT
        )
        self.glossary_path_var = tk.StringVar()
        self.rules_path_var = tk.StringVar()
        self.api_status_var = tk.StringVar()
        self.log_text: ScrolledText | None = None
        self.run_button: ttk.Button | None = None
        self.stop_button: ttk.Button | None = None
        self.rules_preview_text: ScrolledText | None = None
        self.rules_text: ScrolledText | None = None
        self.system_prompt_text: ScrolledText | None = None
        self.flex_mode_button: ttk.Checkbutton | None = None
        self.thinking_level_combo: ttk.Combobox | None = None
        self.seed_entry: ttk.Entry | None = None
        self.gemini_backend_combo: ttk.Combobox | None = None
        self.google_cloud_location_entry: ttk.Entry | None = None

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self._build_widgets()
        self._apply_default_model(force=True)
        self._refresh_provider_specific_controls()
        self._refresh_api_status()
        self._apply_default_resources(force=True)
        self._load_rules_preview()
        self._load_system_prompt_preview()

        self.api_key_var.trace_add("write", self._on_api_key_changed)
        self.provider_var.trace_add("write", self._on_provider_changed)
        self.gemini_backend_var.trace_add("write", self._on_api_key_changed)
        if self.show_target_lang:
            self.target_lang_var.trace_add("write", self._on_target_lang_changed)
        self.rules_path_var.trace_add("write", self._on_rules_path_changed)

    def _build_widgets(self) -> None:
        paned = tk.PanedWindow(self, orient=tk.HORIZONTAL, sashrelief=tk.RAISED, sashwidth=6, opaqueresize=True)
        paned.grid(row=0, column=0, sticky="nsew")

        form = ttk.Frame(paned, padding=12)
        form.columnconfigure(1, weight=1)
        form.rowconfigure(100, weight=1)
        ttk.Label(form, text=self.title).grid(row=0, column=0, columnspan=3, sticky="w")

        row = 1 + self._build_input_row(form, 1)
        self._add_entry_row(form, row=row, label="Source lang", variable=self.source_lang_var)
        row += 1
        if self.show_target_lang:
            self._add_entry_row(form, row=row, label="Target lang", variable=self.target_lang_var)
            row += 1
        if self.supports_provider_controls:
            self._add_combo_row(form, row=row, label="Provider", variable=self.provider_var, values=SUPPORTED_PROVIDER_CHOICES)
            self.gemini_backend_combo = self._add_combo_row(
                form, row=row + 1, label="Gemini backend", variable=self.gemini_backend_var, values=GEMINI_BACKEND_CHOICES, readonly=False
            )
            self.google_cloud_location_entry = self._add_entry_row(
                form, row=row + 2, label="GCP location", variable=self.google_cloud_location_var
            )
            self._add_entry_row(form, row=row + 3, label="Model", variable=self.model_var)
            self.thinking_level_combo = self._add_combo_row(
                form, row=row + 4, label="Thinking level", variable=self.thinking_level_var, values=THINKING_LEVEL_CHOICES, readonly=False
            )
            self.seed_entry = self._add_entry_row(form, row=row + 5, label="Seed", variable=self.seed_var)
            self.flex_mode_button = self._add_check_row(form, row=row + 6, text="Flex mode", variable=self.flex_mode_var, pady=(0, 4))
            self._add_entry_row(form, row=row + 7, label="Batch size", variable=self.batch_size_var)
            self._add_entry_row(form, row=row + 8, label="Parallel requests", variable=self.parallel_requests_var)
            row += 9

        if self.supports_glossary:
            self._add_entry_row(form, row=row, label="Glossary", variable=self.glossary_path_var, browse_command=self._browse_glossary_file)
            row += 1
        if self.supports_rules:
            self._add_entry_row(form, row=row, label="Rules file", variable=self.rules_path_var, browse_command=self._browse_rules_file)
            row += 1
        if self.supports_provider_controls:
            self._add_entry_row(form, row=row, label="API key", variable=self.api_key_var, show="*")
            ttk.Label(form, textvariable=self.api_status_var).grid(row=row + 1, column=0, columnspan=3, sticky="w", pady=(2, 8))
            row += 2

        row = self._build_tool_specific_fields(form, row)

        ttk.Label(form, text="Instructions").grid(row=row, column=0, sticky="nw")
        instructions_notebook = ttk.Notebook(form)
        instructions_notebook.grid(row=row + 1, column=0, columnspan=3, sticky="nsew", pady=(4, 8))
        self.system_prompt_text = self._add_notebook_text_tab(instructions_notebook, self.preview_label, readonly=True)
        if self.supports_rules:
            self.rules_preview_text = self._add_notebook_text_tab(instructions_notebook, "Loaded rules", readonly=True)
            self.rules_text = self._add_notebook_text_tab(instructions_notebook, "Inline override", readonly=False)

        form.rowconfigure(row + 1, weight=1)
        row += 2

        buttons = ttk.Frame(form)
        buttons.grid(row=row, column=0, columnspan=3, sticky="ew")
        buttons.columnconfigure(0, weight=1)
        self._build_extra_buttons(buttons)
        self.run_button = ttk.Button(buttons, text="Run", command=self._start_run)
        self.run_button.grid(row=0, column=1, sticky="e")
        self.stop_button = ttk.Button(buttons, text="Stop", command=self._stop_run, state="disabled")
        self.stop_button.grid(row=0, column=2, sticky="e", padx=(8, 0))
        ttk.Button(buttons, text="Clear log", command=self.clear_log).grid(row=0, column=3, sticky="e", padx=(8, 0))

        log_frame = ttk.LabelFrame(paned, text="Output", padding=8)
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log_text = ScrolledText(log_frame, wrap="word", font=("Consolas", 10), state="disabled")
        self.log_text.grid(row=0, column=0, sticky="nsew")

        paned.add(form, minsize=430, stretch="always")
        paned.add(log_frame, minsize=300, stretch="always")

    def _add_notebook_text_tab(self, notebook: ttk.Notebook, title: str, *, readonly: bool) -> ScrolledText:
        tab = ttk.Frame(notebook, padding=6)
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)
        widget = ScrolledText(tab, wrap="word", font=("Consolas", 10), state="disabled" if readonly else "normal")
        widget.grid(row=0, column=0, sticky="nsew")
        notebook.add(tab, text=title)
        return widget

    def _build_tool_specific_fields(self, parent: ttk.Frame, start_row: int) -> int:
        return start_row

    def _build_extra_buttons(self, buttons: ttk.Frame) -> None:
        return None

    def _build_input_row(self, parent: ttk.Frame, row: int) -> int:
        self._add_entry_row(parent, row=row, label=self.input_label, variable=self.input_file_var, browse_command=self._browse_input_file)
        return 1

    def _add_entry_row(
        self,
        parent: ttk.Frame,
        *,
        row: int,
        label: str,
        variable: tk.StringVar,
        browse_command: object | None = None,
        show: str | None = None,
    ) -> ttk.Entry:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4)
        entry = ttk.Entry(parent, textvariable=variable, show=show or "")
        entry.grid(row=row, column=1, sticky="ew", pady=4)
        if browse_command is not None:
            ttk.Button(parent, text="Browse", command=browse_command).grid(row=row, column=2, sticky="w", padx=(8, 0), pady=4)
        return entry

    def _add_combo_row(
        self,
        parent: ttk.Frame,
        *,
        row: int,
        label: str,
        variable: tk.StringVar,
        values: tuple[str, ...],
        readonly: bool = True,
    ) -> ttk.Combobox:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4)
        combo = ttk.Combobox(parent, textvariable=variable, state="readonly" if readonly else "normal", values=values)
        combo.grid(row=row, column=1, sticky="ew", pady=4)
        return combo

    def _add_check_row(
        self,
        parent: ttk.Frame,
        *,
        row: int,
        text: str,
        variable: tk.BooleanVar,
        pady: tuple[int, int] = (4, 8),
    ) -> ttk.Checkbutton:
        btn = ttk.Checkbutton(parent, text=text, variable=variable)
        btn.grid(row=row, column=0, columnspan=3, sticky="w", pady=pady)
        return btn

    def _browse_open_into(self, variable: tk.StringVar, title: str, filetypes: list[tuple[str, str]]) -> None:
        selected = filedialog.askopenfilename(title=title, filetypes=filetypes)
        if selected:
            variable.set(selected)

    def _browse_save_into(self, variable: tk.StringVar, title: str, extension: str, label: str = "Output files") -> None:
        selected = filedialog.asksaveasfilename(
            title=title,
            defaultextension=extension,
            filetypes=[(label, f"*{extension}"), ("All files", "*.*")],
        )
        if selected:
            variable.set(selected)

    def _browse_input_file(self) -> None:
        self._browse_open_into(self.input_file_var, f"Select input file for {self.title}", self.input_filetypes)

    def _browse_glossary_file(self) -> None:
        self._browse_open_into(self.glossary_path_var, "Select glossary file", GLOSSARY_FILETYPES)

    def _browse_rules_file(self) -> None:
        self._browse_open_into(self.rules_path_var, "Select rules file", RULES_FILETYPES)

    def _base_llm_kwargs(self) -> dict[str, object]:
        return {
            "input_file": self.input_file_var.get(),
            "source_lang": self.source_lang_var.get(),
            "target_lang": self.target_lang_var.get(),
            "provider": self.provider_var.get(),
            "gemini_backend": self.gemini_backend_var.get(),
            "google_cloud_location": self.google_cloud_location_var.get(),
            "model": self.model_var.get(),
            "thinking_level": self.thinking_level_var.get(),
            "seed": self.seed_var.get(),
            "batch_size": self.batch_size_var.get(),
            "parallel_requests": self.parallel_requests_var.get(),
            "glossary_path": self.glossary_path_var.get(),
            "api_key": self.api_key_var.get(),
            "flex_mode": self.flex_mode_var.get(),
        }

    def _inline_rules_str(self) -> str:
        return self.rules_text.get("1.0", "end-1c") if self.rules_text else ""

    def _on_api_key_changed(self, *_args: object) -> None:
        self._refresh_api_status()

    def _on_provider_changed(self, *_args: object) -> None:
        self._apply_default_model()
        self._refresh_provider_specific_controls()
        self._refresh_api_status()

    def _on_target_lang_changed(self, *_args: object) -> None:
        self._apply_default_resources()
        self._load_system_prompt_preview()

    def _on_rules_path_changed(self, *_args: object) -> None:
        self._load_rules_preview()

    def _refresh_api_status(self) -> None:
        if not self.supports_provider_controls:
            self.api_status_var.set("")
            return
        provider_name = _clean(self.provider_var.get()) or DEFAULT_PROVIDER
        try:
            provider_spec = get_translation_provider(provider_name)
        except CliError:
            self.api_status_var.set(f"API key source: invalid provider ({provider_name})")
            return

        api_key_env = provider_spec.api_key_env
        if not api_key_env:
            self.api_status_var.set("API key source: not required")
        elif _clean(self.api_key_var.get()):
            self.api_status_var.set(f"API key source: GUI field ({api_key_env})")
        elif os.environ.get(api_key_env):
            self.api_status_var.set(f"API key source: {api_key_env} environment variable")
        else:
            self.api_status_var.set(f"API key source: missing ({api_key_env})")

    def _refresh_provider_specific_controls(self) -> None:
        if not self.supports_provider_controls:
            return
        provider_name = _clean(self.provider_var.get()) or DEFAULT_PROVIDER
        try:
            spec = get_translation_provider(provider_name)
        except CliError:
            flex_ok = thinking_ok = seed_ok = gemini_ok = False
        else:
            flex_ok = bool(getattr(spec, "supports_flex_mode", False))
            thinking_ok = bool(getattr(spec, "supports_thinking", False))
            seed_ok = bool(getattr(spec, "supports_seed", False))
            gemini_ok = provider_name == "gemini"

        if self.flex_mode_button is not None:
            self.flex_mode_button.configure(state="normal" if flex_ok else "disabled")
        if not flex_ok:
            self.flex_mode_var.set(False)
        if self.thinking_level_combo is not None:
            self.thinking_level_combo.configure(state="normal" if thinking_ok else "disabled")
        if not thinking_ok:
            self.thinking_level_var.set("")
        if self.seed_entry is not None:
            self.seed_entry.configure(state="normal" if seed_ok else "disabled")
        if not seed_ok:
            self.seed_var.set("")
        for widget in (self.gemini_backend_combo, self.google_cloud_location_entry):
            if widget is not None:
                widget.configure(state="normal" if gemini_ok else "disabled")

    def _apply_default_model(self, force: bool = False) -> None:
        if not self.supports_provider_controls:
            return
        provider_name = _clean(self.provider_var.get()) or DEFAULT_PROVIDER
        try:
            new_default = resolve_provider_model(provider_name, None)
        except CliError:
            new_default = DEFAULT_MODEL
        model_value, self._auto_model = choose_resource_field_value(
            self.model_var.get(), self._auto_model, new_default, force=force
        )
        if model_value != self.model_var.get():
            self.model_var.set(model_value)

    def _apply_default_resources(self, force: bool = False) -> None:
        glossary_path, rules_path = detect_default_resource_paths(self.target_lang_var.get(), base_dir=self.resource_root)
        if self.supports_glossary:
            val, self._auto_glossary_path = choose_resource_field_value(
                self.glossary_path_var.get(), self._auto_glossary_path, glossary_path, force=force
            )
            if val != self.glossary_path_var.get():
                self.glossary_path_var.set(val)
        if self.supports_rules:
            val, self._auto_rules_path = choose_resource_field_value(
                self.rules_path_var.get(), self._auto_rules_path, rules_path, force=force
            )
            if val != self.rules_path_var.get():
                self.rules_path_var.set(val)

    def _load_rules_preview(self) -> None:
        if self.supports_rules:
            _set_readonly_text(
                self.rules_preview_text,
                read_text_file_or_empty(self.rules_path_var.get()) or "No rules file loaded.",
            )

    def _load_system_prompt_preview(self) -> None:
        _set_readonly_text(
            self.system_prompt_text,
            build_system_prompt_preview(self.tool_key, self.target_lang_var.get()),
        )

    def _start_run(self) -> None:
        self.app.start_run(self)

    def _stop_run(self) -> None:
        self.app.stop_run(self)

    def set_running(self, active: bool, any_process_running: bool) -> None:
        if self.run_button is not None:
            self.run_button.configure(state="disabled" if any_process_running else "normal")
        if self.stop_button is not None:
            self.stop_button.configure(state="normal" if active and any_process_running else "disabled")

    def append_log(self, text: str) -> None:
        if self.log_text is None:
            return
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text)
        self.log_text.update_idletasks()
        self.log_text.see("end")
        self.log_text.yview_moveto(1.0)
        self.log_text.configure(state="disabled")

    def clear_log(self) -> None:
        if self.log_text is not None:
            self.log_text.configure(state="normal")
            self.log_text.delete("1.0", "end")
            self.log_text.configure(state="disabled")

    def build_env(self) -> dict[str, str]:
        if not self.supports_provider_controls:
            return dict(os.environ)
        return build_script_env(
            self.api_key_var.get(),
            provider=self.provider_var.get(),
            gemini_backend=self.gemini_backend_var.get(),
            google_cloud_location=self.google_cloud_location_var.get(),
        )

    def build_command(self) -> list[str]:
        raise NotImplementedError


class ProcessToolTab(BaseToolTab):
    def __init__(self, app: "ProcessGuiApp", notebook: ttk.Notebook) -> None:
        self.source_file_var = tk.StringVar()
        self.translation_scope_var = tk.StringVar(value=translate_task.DEFAULT_TRANSLATION_SCOPE)
        self.warnings_report_var = tk.BooleanVar(value=True)
        self.selected_input_files: tuple[str, ...] = ()
        self._selected_input_files_display = ""
        self.input_files_button: ttk.Button | None = None
        self.input_folder_button: ttk.Button | None = None
        self.debug_request_button: ttk.Button | None = None
        super().__init__(
            app,
            notebook,
            tool_key="process",
            title="Translate",
            script_name="translate_cli.py",
            input_filetypes=TRANSLATABLE_FILETYPES,
            supports_glossary=True,
            supports_rules=True,
            input_label="Input file(s) / folder",
        )

    def _build_input_row(self, parent: ttk.Frame, row: int) -> int:
        ttk.Label(parent, text=self.input_label).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(parent, textvariable=self.input_file_var).grid(row=row, column=1, sticky="ew", pady=4)
        btn_frame = ttk.Frame(parent)
        btn_frame.grid(row=row, column=2, sticky="nw", padx=(8, 0), pady=4)
        self.input_files_button = ttk.Button(btn_frame, text="Input files", command=self._browse_input_file)
        self.input_files_button.grid(row=0, column=0, sticky="ew")
        self.input_folder_button = ttk.Button(btn_frame, text="Input folder", command=self._browse_input_folder)
        self.input_folder_button.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        return 1

    def _browse_input_file(self) -> None:
        selected = tuple(
            filedialog.askopenfilenames(title=f"Select input files for {self.title}", filetypes=self.input_filetypes)
        )
        if selected:
            self.selected_input_files = selected
            self._selected_input_files_display = summarize_input_files(selected)
            self.input_file_var.set(self._selected_input_files_display)

    def _browse_input_folder(self) -> None:
        selected = filedialog.askdirectory(title=f"Select input folder for {self.title}", mustexist=True)
        if not selected:
            return
        try:
            resolved = translate_task.resolve_translation_input_paths([selected])
        except ValueError as exc:
            messagebox.showwarning("No supported files", str(exc))
            return
        self.selected_input_files = (selected,)
        self._selected_input_files_display = summarize_recursive_input_folder(selected, len(resolved))
        self.input_file_var.set(self._selected_input_files_display)

    def _resolve_selected_input_files(self) -> tuple[str, ...]:
        display = _clean(self.input_file_var.get())
        if self.selected_input_files and display == self._selected_input_files_display:
            return self.selected_input_files
        return (display,) if display else ()

    def _build_tool_specific_fields(self, parent: ttk.Frame, start_row: int) -> int:
        self._add_entry_row(
            parent,
            row=start_row,
            label="Source file",
            variable=self.source_file_var,
            browse_command=lambda: self._browse_open_into(self.source_file_var, "Select source file", TRANSLATABLE_FILETYPES),
        )
        ttk.Label(parent, text="Required for Android .xml translation runs.").grid(
            row=start_row + 1, column=0, columnspan=3, sticky="w", pady=(0, 8)
        )
        self._add_combo_row(
            parent,
            row=start_row + 2,
            label="Translate scope",
            variable=self.translation_scope_var,
            values=translate_task.TRANSLATION_SCOPE_CHOICES,
        )
        self._add_check_row(
            parent,
            row=start_row + 3,
            text="Write translation warnings JSON report",
            variable=self.warnings_report_var,
            pady=(0, 8),
        )
        return start_row + 4

    def build_config(self) -> ProcessGuiConfig:
        input_files = self._resolve_selected_input_files()
        base = self._base_llm_kwargs()
        base["input_file"] = input_files[0] if len(input_files) == 1 else self.input_file_var.get()
        return ProcessGuiConfig(
            **base,
            input_files=input_files,
            source_file=self.source_file_var.get(),
            rules_path=self.rules_path_var.get(),
            rules_str=self._inline_rules_str(),
            translation_scope=self.translation_scope_var.get(),
            warnings_report=self.warnings_report_var.get(),
        )

    def _build_extra_buttons(self, buttons: ttk.Frame) -> None:
        self.debug_request_button = ttk.Button(
            buttons,
            text="Save debug request...",
            command=self._save_debug_request,
        )
        self.debug_request_button.grid(row=0, column=0, sticky="w")

    def set_running(self, active: bool, any_process_running: bool) -> None:
        super().set_running(active=active, any_process_running=any_process_running)
        if self.debug_request_button is not None:
            self.debug_request_button.configure(state="disabled" if any_process_running else "normal")

    def _save_debug_request(self) -> None:
        config = self.build_config()
        errors = validate_process_gui_config(config, require_api_key=False)
        if errors:
            messagebox.showerror("Invalid settings", "\n".join(errors))
            return
        selected = filedialog.asksaveasfilename(
            title="Save prepared HTTP request JSON",
            defaultextension=".json",
            initialfile=build_default_debug_request_filename(config),
            filetypes=JSON_FILETYPES,
        )
        if not selected:
            return
        try:
            command = build_process_command(config, dump_request_path=selected)
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return
        env = build_script_env(
            "",
            provider=self.provider_var.get(),
            gemini_backend=self.gemini_backend_var.get(),
            google_cloud_location=self.google_cloud_location_var.get(),
        )
        self.app.start_run(self, command=command, env=env)

    def build_command(self) -> list[str]:
        return build_process_command(self.build_config())


class ExtractToolTab(BaseToolTab):
    def __init__(self, app: "ProcessGuiApp", notebook: ttk.Notebook) -> None:
        self.mode_var = tk.StringVar(value="missing")
        self.out_format_var = tk.StringVar(value="po")
        self.out_path_var = tk.StringVar()
        self.max_terms_per_batch_var = tk.StringVar(value="80")
        self.max_attempts_var = tk.StringVar(value="5")
        super().__init__(
            app,
            notebook,
            tool_key="extract",
            title="Extract Terms",
            script_name="translate_cli.py",
            input_filetypes=TRANSLATABLE_FILETYPES,
            supports_glossary=True,
            supports_rules=True,
        )

    def _build_tool_specific_fields(self, parent: ttk.Frame, start_row: int) -> int:
        self._add_combo_row(parent, row=start_row, label="Mode", variable=self.mode_var, values=EXTRACT_MODE_CHOICES)
        self._add_combo_row(
            parent, row=start_row + 1, label="Output format", variable=self.out_format_var, values=EXTRACT_OUTPUT_CHOICES
        )
        self._add_entry_row(
            parent,
            row=start_row + 2,
            label="Output path",
            variable=self.out_path_var,
            browse_command=lambda: self._browse_save_into(
                self.out_path_var,
                "Select output file",
                ".json" if (_clean(self.out_format_var.get()) or "po") == "json" else ".po",
            ),
        )
        self._add_entry_row(parent, row=start_row + 3, label="Max terms / batch", variable=self.max_terms_per_batch_var)
        self._add_entry_row(parent, row=start_row + 4, label="Max attempts", variable=self.max_attempts_var)
        return start_row + 5

    def build_config(self) -> ExtractGuiConfig:
        return ExtractGuiConfig(
            **self._base_llm_kwargs(),
            rules_path=self.rules_path_var.get(),
            rules_str=self._inline_rules_str(),
            mode=self.mode_var.get(),
            out_format=self.out_format_var.get(),
            out_path=self.out_path_var.get(),
            max_terms_per_batch=self.max_terms_per_batch_var.get(),
            max_attempts=self.max_attempts_var.get(),
        )

    def build_command(self) -> list[str]:
        return build_extract_command(self.build_config())


class LocalExtractToolTab(BaseToolTab):
    def __init__(self, app: "ProcessGuiApp", notebook: ttk.Notebook) -> None:
        self.glossary_source_path_var = tk.StringVar(value=detect_default_glossary_source_path(app.resource_root))
        self.mode_var = tk.StringVar(value="missing")
        self.max_length_var = tk.StringVar(value="1")
        self.out_path_var = tk.StringVar()
        self.include_rejected_var = tk.BooleanVar(value=False)
        self.to_po_var = tk.BooleanVar(value=False)
        self.include_borderline_var = tk.BooleanVar(value=False)
        self.mode_combo: ttk.Combobox | None = None
        self.max_length_combo: ttk.Combobox | None = None
        self.include_rejected_button: ttk.Checkbutton | None = None
        self.include_borderline_button: ttk.Checkbutton | None = None
        self.input_file_button: ttk.Button | None = None
        self.input_folder_button: ttk.Button | None = None
        super().__init__(
            app,
            notebook,
            tool_key="extract_local",
            title="Local Extract",
            script_name="translate_cli.py",
            input_filetypes=LOCAL_EXTRACT_FILETYPES,
            supports_glossary=False,
            supports_rules=False,
            show_target_lang=False,
            input_label="Input file / folder / JSON",
            supports_provider_controls=False,
            preview_label="Task info",
        )
        self.to_po_var.trace_add("write", self._on_to_po_changed)
        self._refresh_local_mode_controls()

    def _build_input_row(self, parent: ttk.Frame, row: int) -> int:
        ttk.Label(parent, text=self.input_label).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(parent, textvariable=self.input_file_var).grid(row=row, column=1, sticky="ew", pady=4)
        btn_frame = ttk.Frame(parent)
        btn_frame.grid(row=row, column=2, sticky="nw", padx=(8, 0), pady=4)
        self.input_file_button = ttk.Button(btn_frame, text="Source file", command=self._browse_local_extract_file)
        self.input_file_button.grid(row=0, column=0, sticky="ew")
        self.input_folder_button = ttk.Button(btn_frame, text="Source folder", command=self._browse_local_extract_folder)
        self.input_folder_button.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        return 1

    def _build_tool_specific_fields(self, parent: ttk.Frame, start_row: int) -> int:
        self._add_check_row(
            parent, row=start_row, text="Convert local JSON to PO handoff", variable=self.to_po_var, pady=(4, 4)
        )
        self.mode_combo = self._add_combo_row(
            parent, row=start_row + 1, label="Mode", variable=self.mode_var, values=EXTRACT_MODE_CHOICES
        )
        self.max_length_combo = self._add_combo_row(
            parent, row=start_row + 2, label="Max length", variable=self.max_length_var, values=LOCAL_EXTRACT_MAX_LENGTH_CHOICES
        )
        self._add_entry_row(
            parent,
            row=start_row + 3,
            label="Glossary source",
            variable=self.glossary_source_path_var,
            browse_command=lambda: self._browse_open_into(
                self.glossary_source_path_var, "Select glossary source file", GLOSSARY_SOURCE_FILETYPES
            ),
        )
        self._add_entry_row(
            parent,
            row=start_row + 4,
            label="Output path",
            variable=self.out_path_var,
            browse_command=lambda: self._browse_save_into(
                self.out_path_var, "Select output file", ".po" if self.to_po_var.get() else ".json"
            ),
        )
        self.include_rejected_button = self._add_check_row(
            parent, row=start_row + 5, text="Include rejected terms in JSON output", variable=self.include_rejected_var, pady=(4, 0)
        )
        self.include_borderline_button = self._add_check_row(
            parent,
            row=start_row + 6,
            text="Include borderline terms in generated PO handoff",
            variable=self.include_borderline_var,
            pady=(0, 8),
        )
        return start_row + 7

    def _on_to_po_changed(self, *_args: object) -> None:
        self._refresh_local_mode_controls()

    def _refresh_local_mode_controls(self) -> None:
        to_po_mode = self.to_po_var.get()
        if self.mode_combo is not None:
            self.mode_combo.configure(state="disabled" if to_po_mode else "readonly")
        if self.max_length_combo is not None:
            self.max_length_combo.configure(state="disabled" if to_po_mode else "readonly")
        if self.include_rejected_button is not None:
            self.include_rejected_button.configure(state="disabled" if to_po_mode else "normal")
        if self.include_borderline_button is not None:
            self.include_borderline_button.configure(state="normal")
        if self.input_file_button is not None:
            self.input_file_button.configure(text="JSON file" if to_po_mode else "Source file")
        if self.input_folder_button is not None:
            self.input_folder_button.configure(state="disabled" if to_po_mode else "normal")
        if to_po_mode:
            self.include_rejected_var.set(False)

    def _browse_input_file(self) -> None:
        self._browse_local_extract_file()

    def _browse_local_extract_file(self) -> None:
        title, filetypes = get_local_extract_file_dialog_config(self.to_po_var.get())
        self._browse_open_into(self.input_file_var, title, filetypes)

    def _browse_local_extract_folder(self) -> None:
        if not self.to_po_var.get():
            selected = filedialog.askdirectory(title="Select source folder for local extraction", mustexist=True)
            if selected:
                self.input_file_var.set(selected)

    def build_config(self) -> LocalExtractGuiConfig:
        return LocalExtractGuiConfig(
            input_file=self.input_file_var.get(),
            source_lang=self.source_lang_var.get(),
            glossary_source_path=self.glossary_source_path_var.get(),
            mode=self.mode_var.get(),
            max_length=self.max_length_var.get(),
            out_path=self.out_path_var.get(),
            include_rejected=self.include_rejected_var.get(),
            to_po=self.to_po_var.get(),
            also_po=not self.to_po_var.get(),
            include_borderline=self.include_borderline_var.get(),
        )

    def build_command(self) -> list[str]:
        return build_local_extract_command(self.build_config())


class CheckToolTab(BaseToolTab):
    def __init__(self, app: "ProcessGuiApp", notebook: ttk.Notebook) -> None:
        self.num_messages_var = tk.StringVar()
        self.out_path_var = tk.StringVar()
        self.include_ok_var = tk.BooleanVar(value=False)
        self.max_attempts_var = tk.StringVar(value="5")
        super().__init__(
            app,
            notebook,
            tool_key="check",
            title="Check Translations",
            script_name="translate_cli.py",
            input_filetypes=CHECK_FILETYPES,
            supports_glossary=True,
            supports_rules=True,
        )

    def _build_tool_specific_fields(self, parent: ttk.Frame, start_row: int) -> int:
        self._add_entry_row(
            parent,
            row=start_row,
            label="Output path",
            variable=self.out_path_var,
            browse_command=lambda: self._browse_save_into(self.out_path_var, "Select output report path", ".json", "JSON files"),
        )
        self._add_entry_row(parent, row=start_row + 1, label="Probe / num messages", variable=self.num_messages_var)
        self._add_entry_row(parent, row=start_row + 2, label="Max attempts", variable=self.max_attempts_var)
        self._add_check_row(parent, row=start_row + 3, text="Include entries with no issues", variable=self.include_ok_var)
        return start_row + 4

    def build_config(self) -> CheckGuiConfig:
        return CheckGuiConfig(
            **self._base_llm_kwargs(),
            rules_path=self.rules_path_var.get(),
            rules_str=self._inline_rules_str(),
            num_messages=self.num_messages_var.get(),
            out_path=self.out_path_var.get(),
            include_ok=self.include_ok_var.get(),
            max_attempts=self.max_attempts_var.get(),
        )

    def build_command(self) -> list[str]:
        return build_check_command(self.build_config())


class ReviseToolTab(BaseToolTab):
    def __init__(self, app: "ProcessGuiApp", notebook: ttk.Notebook) -> None:
        self.source_file_var = tk.StringVar()
        self.out_path_var = tk.StringVar()
        self.num_messages_var = tk.StringVar()
        self.max_attempts_var = tk.StringVar(value="5")
        self.in_place_var = tk.BooleanVar(value=False)
        self.dry_run_var = tk.BooleanVar(value=False)
        self.instruction_text: ScrolledText | None = None
        super().__init__(
            app,
            notebook,
            tool_key="revise",
            title="Revise Translations",
            script_name="translate_cli.py",
            input_filetypes=TRANSLATABLE_FILETYPES,
            supports_glossary=True,
            supports_rules=True,
        )

    def _build_tool_specific_fields(self, parent: ttk.Frame, start_row: int) -> int:
        self._add_entry_row(
            parent,
            row=start_row,
            label="Source file",
            variable=self.source_file_var,
            browse_command=lambda: self._browse_open_into(self.source_file_var, "Select source file", TRANSLATABLE_FILETYPES),
        )
        ttk.Label(parent, text="Required for Android .xml, .strings, .resx, and .txt revision runs.").grid(
            row=start_row + 1, column=0, columnspan=3, sticky="w", pady=(0, 8)
        )
        self._add_entry_row(
            parent,
            row=start_row + 2,
            label="Output path",
            variable=self.out_path_var,
            browse_command=lambda: self._browse_save_into(
                self.out_path_var,
                "Select revised output file",
                os.path.splitext(_clean(self.input_file_var.get()))[1] or ".txt",
                "Matching files",
            ),
        )
        self._add_entry_row(parent, row=start_row + 3, label="Probe / num messages", variable=self.num_messages_var)
        self._add_entry_row(parent, row=start_row + 4, label="Max attempts", variable=self.max_attempts_var)
        self._add_check_row(parent, row=start_row + 5, text="Overwrite input file", variable=self.in_place_var, pady=(4, 0))
        self._add_check_row(parent, row=start_row + 6, text="Dry run only", variable=self.dry_run_var, pady=(0, 8))
        ttk.Label(parent, text="Instruction").grid(row=start_row + 7, column=0, sticky="nw")
        self.instruction_text = ScrolledText(parent, wrap="word", height=6, font=("Consolas", 10))
        self.instruction_text.grid(row=start_row + 8, column=0, columnspan=3, sticky="nsew", pady=(4, 8))
        return start_row + 9

    def build_config(self) -> ReviseGuiConfig:
        return ReviseGuiConfig(
            **self._base_llm_kwargs(),
            source_file=self.source_file_var.get(),
            rules_path=self.rules_path_var.get(),
            rules_str=self._inline_rules_str(),
            instruction=self.instruction_text.get("1.0", "end-1c") if self.instruction_text else "",
            num_messages=self.num_messages_var.get(),
            out_path=self.out_path_var.get(),
            max_attempts=self.max_attempts_var.get(),
            in_place=self.in_place_var.get(),
            dry_run=self.dry_run_var.get(),
        )

    def build_command(self) -> list[str]:
        return build_revise_command(self.build_config())


class ProcessGuiApp(ttk.Frame):
    def __init__(self, master: tk.Tk):
        super().__init__(master, padding=12)
        self.master = master
        self.resource_root = build_resource_root()
        self.api_key_var = tk.StringVar()
        self.provider_var = tk.StringVar(value=DEFAULT_PROVIDER)
        self.gemini_backend_var = tk.StringVar(value=DEFAULT_GEMINI_BACKEND)
        self.google_cloud_location_var = tk.StringVar(value="global")
        self.thinking_level_var = tk.StringVar()
        self.seed_var = tk.StringVar()
        self.flex_mode_var = tk.BooleanVar(value=False)
        self.queue: queue.Queue[tuple[str, str, object]] = queue.Queue()
        self.process: subprocess.Popen[str] | None = None
        self.active_tool_key: str | None = None
        self.active_log_handle: TextIO | None = None
        self.active_log_path: str | None = None
        self.progress_value_var = tk.DoubleVar(value=0.0)
        self.progress_text_var = tk.StringVar(value="0.0%")
        self.status_text_var = tk.StringVar(value="Ready.")
        self.tabs: dict[str, BaseToolTab] = {}
        self._clipboard_menu = tk.Menu(self, tearoff=False)
        self._clipboard_target: tk.Misc | None = None

        self.master.title("Translation Tools Tk Launcher")
        self.master.geometry("1180x820")
        self.master.minsize(980, 680)
        self.master.columnconfigure(0, weight=1)
        self.master.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        self._build_widgets()
        self._bind_clipboard_shortcuts()
        self.after(100, self._poll_queue)

    def _build_widgets(self) -> None:
        ttk.Label(self, text="Run translation, revision, glossary extraction, and QA from one Tk interface.").grid(
            row=0, column=0, sticky="w"
        )
        notebook = ttk.Notebook(self)
        notebook.grid(row=1, column=0, sticky="nsew", pady=(10, 10))
        for tab_cls, label in (
            (ProcessToolTab, "Translate"),
            (ReviseToolTab, "Revise"),
            (ExtractToolTab, "Extract"),
            (LocalExtractToolTab, "Local Extract"),
            (CheckToolTab, "Check"),
        ):
            tab = tab_cls(self, notebook)
            self.tabs[tab.tool_key] = tab
            notebook.add(tab, text=label)

        status_frame = ttk.Frame(self)
        status_frame.grid(row=2, column=0, sticky="ew")
        status_frame.columnconfigure(1, weight=1)
        ttk.Label(status_frame, text="Status").grid(row=0, column=0, sticky="w")
        ttk.Progressbar(status_frame, maximum=100.0, variable=self.progress_value_var).grid(
            row=0, column=1, sticky="ew", padx=(8, 8)
        )
        ttk.Label(status_frame, textvariable=self.status_text_var).grid(row=0, column=2, sticky="w")
        ttk.Label(status_frame, textvariable=self.progress_text_var, width=8).grid(row=0, column=3, sticky="e", padx=(8, 0))
        self.grid(sticky="nsew")

    def _widget_class_name(self, widget: tk.Misc | None) -> str:
        if widget is None:
            return ""
        try:
            return str(widget.winfo_class() or "")
        except tk.TclError:
            return ""

    def _widget_state(self, widget: tk.Misc | None) -> str:
        cget = getattr(widget, "cget", None)
        if not callable(cget):
            return ""
        try:
            return str(cget("state") or "")
        except (tk.TclError, TypeError):
            return ""

    def _is_text_widget(self, widget: tk.Misc | None) -> bool:
        return self._widget_class_name(widget) == "Text"

    def _supports_clipboard_widget(self, widget: tk.Misc | None) -> bool:
        return widget_supports_clipboard(self._widget_class_name(widget))

    def _widget_is_editable(self, widget: tk.Misc | None) -> bool:
        return widget_is_editable(self._widget_class_name(widget), self._widget_state(widget))

    def _selected_text(self, widget: tk.Misc | None) -> str:
        if widget is None or not self._supports_clipboard_widget(widget):
            return ""
        try:
            if self._is_text_widget(widget):
                return str(widget.get("sel.first", "sel.last"))
            selection_present = getattr(widget, "selection_present", None)
            if callable(selection_present) and not selection_present():
                return ""
            return str(widget.selection_get())
        except (tk.TclError, AttributeError):
            return ""

    def _bind_clipboard_shortcuts(self) -> None:
        self._clipboard_menu.add_command(label="Cut", command=self._menu_cut)
        self._clipboard_menu.add_command(label="Copy", command=self._menu_copy)
        self._clipboard_menu.add_command(label="Paste", command=self._menu_paste)
        self._clipboard_menu.add_separator()
        self._clipboard_menu.add_command(label="Select All", command=self._menu_select_all)

        bindings = (
            ("<Control-a>", self._handle_select_all),
            ("<Control-A>", self._handle_select_all),
            ("<Control-c>", self._handle_copy),
            ("<Control-C>", self._handle_copy),
            ("<Control-v>", self._handle_paste),
            ("<Control-V>", self._handle_paste),
            ("<Control-x>", self._handle_cut),
            ("<Control-X>", self._handle_cut),
            ("<Control-Insert>", self._handle_copy),
            ("<Shift-Insert>", self._handle_paste),
            ("<Shift-Delete>", self._handle_cut),
            ("<Button-3>", self._show_clipboard_menu),
        )
        for widget_class in sorted(CLIPBOARD_WIDGET_CLASSES):
            for seq, handler in bindings:
                self.master.bind_class(widget_class, seq, handler, add="+")

    def _event_widget(self, event: tk.Event[tk.Misc] | None) -> tk.Misc | None:
        if event is not None and getattr(event, "widget", None) is not None:
            return event.widget
        return self.master.focus_get()

    def _copy_selection_to_clipboard(self, widget: tk.Misc | None) -> bool:
        selected = self._selected_text(widget)
        if not selected:
            return False
        self.master.clipboard_clear()
        self.master.clipboard_append(selected)
        return True

    def _handle_copy(self, event: tk.Event[tk.Misc] | None = None) -> str | None:
        widget = self._event_widget(event)
        if not self._supports_clipboard_widget(widget):
            return None
        self._copy_selection_to_clipboard(widget)
        return "break"

    def _handle_cut(self, event: tk.Event[tk.Misc] | None = None) -> str | None:
        widget = self._event_widget(event)
        if not self._supports_clipboard_widget(widget):
            return None
        if self._widget_is_editable(widget) and self._copy_selection_to_clipboard(widget):
            widget.delete("sel.first", "sel.last")
        return "break"

    def _handle_paste(self, event: tk.Event[tk.Misc] | None = None) -> str | None:
        widget = self._event_widget(event)
        if not self._supports_clipboard_widget(widget):
            return None
        if self._widget_is_editable(widget):
            try:
                text = self.master.clipboard_get()
            except tk.TclError:
                return "break"
            try:
                widget.delete("sel.first", "sel.last")
            except tk.TclError:
                pass
            widget.insert("insert", text)
        return "break"

    def _handle_select_all(self, event: tk.Event[tk.Misc] | None = None) -> str | None:
        widget = self._event_widget(event)
        if not self._supports_clipboard_widget(widget):
            return None
        try:
            widget.focus_set()
            if self._is_text_widget(widget):
                widget.tag_add("sel", "1.0", "end-1c")
                widget.mark_set("insert", "1.0")
                widget.see("insert")
            else:
                widget.selection_range(0, "end")
                widget.icursor("end")
        except (tk.TclError, AttributeError):
            return None
        return "break"

    def _show_clipboard_menu(self, event: tk.Event[tk.Misc]) -> str | None:
        widget = self._event_widget(event)
        if not self._supports_clipboard_widget(widget):
            return None
        self._clipboard_target = widget
        editable = self._widget_is_editable(widget)
        has_selection = bool(self._selected_text(widget))
        try:
            has_clipboard = bool(self.master.clipboard_get())
        except tk.TclError:
            has_clipboard = False

        self._clipboard_menu.entryconfigure(0, state="normal" if editable and has_selection else "disabled")
        self._clipboard_menu.entryconfigure(1, state="normal" if has_selection else "disabled")
        self._clipboard_menu.entryconfigure(2, state="normal" if editable and has_clipboard else "disabled")
        self._clipboard_menu.entryconfigure(4, state="normal")
        try:
            self._clipboard_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self._clipboard_menu.grab_release()
        return "break"

    def _run_menu_action(self, action) -> None:
        if self._clipboard_target is not None:
            try:
                self._clipboard_target.focus_set()
            except tk.TclError:
                pass
        action()

    def _menu_cut(self) -> None:
        self._run_menu_action(self._handle_cut)

    def _menu_copy(self) -> None:
        self._run_menu_action(self._handle_copy)

    def _menu_paste(self) -> None:
        self._run_menu_action(self._handle_paste)

    def _menu_select_all(self) -> None:
        self._run_menu_action(self._handle_select_all)

    def _set_status(self, text: str, percent: float | None = None) -> None:
        if percent is not None:
            clamped = _clamp_percent(percent)
            self.progress_value_var.set(clamped)
            self.progress_text_var.set(f"{clamped:.1f}%")
        self.status_text_var.set(text)

    def _set_running_state(self, active_tool_key: str | None) -> None:
        any_running = active_tool_key is not None
        for tool_key, tab in self.tabs.items():
            tab.set_running(active=tool_key == active_tool_key, any_process_running=any_running)

    def _close_run_log(self) -> None:
        if self.active_log_handle is not None:
            try:
                self.active_log_handle.close()
            except OSError:
                pass
        self.active_log_handle = None
        self.active_log_path = None

    def _start_run_log(self, tab: BaseToolTab) -> str | None:
        self._close_run_log()
        os.makedirs(build_log_dir(self.resource_root), exist_ok=True)
        log_path = build_run_log_path(tab.tool_key, tab.input_file_var.get(), base_dir=self.resource_root)
        self.active_log_handle = open(log_path, "w", encoding="utf-8", newline="")
        self.active_log_path = log_path
        return log_path

    def _append_tool_output(self, tool_key: str, text: str) -> None:
        if (tab := self.tabs.get(tool_key)) is not None:
            tab.append_log(text)
        if tool_key == self.active_tool_key and self.active_log_handle is not None:
            self.active_log_handle.write(text)
            self.active_log_handle.flush()

    def start_run(
        self,
        tab: BaseToolTab,
        *,
        command: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        if self.process is not None and self.process.poll() is None:
            if self.active_tool_key != tab.tool_key:
                messagebox.showinfo("Busy", "Another script is already running. Stop it before starting a new one.")
            return
        try:
            resolved_command = list(command) if command is not None else tab.build_command()
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return

        resolved_env = dict(env) if env is not None else tab.build_env()
        self.active_tool_key = tab.tool_key
        log_path = log_error = None
        try:
            log_path = self._start_run_log(tab)
        except OSError as exc:
            log_error = str(exc)

        self._set_running_state(tab.tool_key)
        self._set_status(f"Running {tab.title}", 0.0)
        if log_path:
            self._append_tool_output(tab.tool_key, f"Log file: {log_path}\n")
        elif log_error:
            self._append_tool_output(tab.tool_key, f"Warning: could not open log file: {log_error}\n")
        self._append_tool_output(tab.tool_key, f"$ {subprocess.list2cmdline(resolved_command)}\n")
        if desc := describe_provider_environment(tab.provider_var.get() if tab.supports_provider_controls else "", resolved_env):
            self._append_tool_output(tab.tool_key, f"{desc}\n")
        self._append_tool_output(tab.tool_key, f"Starting {tab.script_name}...\n\n")

        threading.Thread(target=self._run_process, args=(tab.tool_key, resolved_command, resolved_env), daemon=True).start()

    def stop_run(self, tab: BaseToolTab | None = None) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        if tab is not None and self.active_tool_key != tab.tool_key:
            return
        active_tab = self.tabs.get(self.active_tool_key or "")
        if active_tab is not None:
            self._append_tool_output(active_tab.tool_key, "\nStopping process...\n")
        self._set_status("Stopping current script...")
        try:
            self.process.terminate()
        except OSError as exc:
            if active_tab is not None:
                active_tab.append_log(f"Stop failed: {exc}\n")

    def _run_process(self, tool_key: str, command: list[str], env: dict[str, str]) -> None:
        try:
            process = subprocess.Popen(
                command,
                cwd=build_resource_root(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
        except Exception as exc:
            self.queue.put(("error", tool_key, str(exc)))
            return
        self.process = process
        try:
            if process.stdout is not None:
                for line in process.stdout:
                    self.queue.put(("line", tool_key, line))
            self.queue.put(("done", tool_key, process.wait()))
        finally:
            self.process = None

    def _poll_queue(self) -> None:
        try:
            while True:
                event, tool_key, payload = self.queue.get_nowait()
                tab = self.tabs.get(tool_key)
                if tab is None:
                    continue
                if event == "line":
                    line = str(payload)
                    self._append_tool_output(tool_key, line)
                    if tool_key == self.active_tool_key and (pct := parse_progress_percent(line)) is not None:
                        self._set_status(f"Running {tab.title}", pct)
                elif event == "error":
                    self._append_tool_output(tool_key, f"\nFailed to start {tab.script_name}: {payload}\n")
                    self.active_tool_key = None
                    self._set_running_state(None)
                    self._set_status(f"Failed to start {tab.title}")
                    self._close_run_log()
                    messagebox.showerror("Launch failed", f"Failed to start {tab.script_name}:\n{payload}")
                elif event == "done":
                    code = int(payload)
                    self._append_tool_output(tool_key, f"\n{tab.script_name} exited with code {code}.\n")
                    if self.active_log_path:
                        self._append_tool_output(tool_key, f"Log saved to: {self.active_log_path}\n")
                    was_active = tool_key == self.active_tool_key
                    self.active_tool_key = None
                    self._set_running_state(None)
                    self._close_run_log()
                    if code == 0:
                        if was_active:
                            self._set_status(f"{tab.title} completed.", 100.0)
                        messagebox.showinfo("Completed", f"{tab.script_name} finished successfully.")
                    else:
                        self._set_status(f"{tab.title} failed (exit {code}).", self.progress_value_var.get())
                        messagebox.showerror("Process failed", f"{tab.script_name} exited with code {code}.")
        except queue.Empty:
            pass
        finally:
            self.after(100, self._poll_queue)


def main() -> None:
    root = tk.Tk()
    ProcessGuiApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
