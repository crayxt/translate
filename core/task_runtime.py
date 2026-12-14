from __future__ import annotations

from dataclasses import dataclass
import json
import sys
from typing import Any, Callable, Dict

from core.providers import DEFAULT_PROVIDER, TranslationProvider, get_translation_provider, validate_provider_seed
from core.system_instructions import append_project_rules
from core.task_resources import TaskResourceContext, load_task_resource_context


@dataclass(slots=True)
class TaskRuntimeContext:
    """Provider client plus resolved task resources for one command run."""
    provider: TranslationProvider
    client: Any
    resources: TaskResourceContext


def build_task_runtime_context(
    *,
    provider_name: str | None,
    target_lang: str,
    flex_mode: bool = False,
    seed: int | None = None,
    explicit_glossary_path: str | None = None,
    explicit_rules_path: str | None = None,
    inline_rules: str | None = None,
    include_glossary: bool = True,
    include_rules: bool = True,
    load_glossary_pairs_flag: bool = False,
    create_client: bool = True,
    get_translation_provider_fn: Callable[[str | None], TranslationProvider] = get_translation_provider,
    load_task_resource_context_fn: Callable[..., TaskResourceContext] = load_task_resource_context,
) -> TaskRuntimeContext:
    """Create the provider client and load any task-level resource files."""
    provider = get_translation_provider_fn(provider_name)
    validate_provider_seed(provider, seed)
    client = provider.create_client_from_env(flex_mode=flex_mode) if create_client else None
    resources = load_task_resource_context_fn(
        target_lang=target_lang,
        explicit_glossary_path=explicit_glossary_path,
        explicit_rules_path=explicit_rules_path,
        inline_rules=inline_rules,
        include_glossary=include_glossary,
        include_rules=include_rules,
        load_glossary_pairs_flag=load_glossary_pairs_flag,
    )
    return TaskRuntimeContext(provider=provider, client=client, resources=resources)


def build_provider_generation_config(
    *,
    provider: TranslationProvider = DEFAULT_PROVIDER,
    thinking_level: str | None = None,
    json_schema: dict[str, Any],
    system_instruction: str,
    project_rules: str | None = None,
    flex_mode: bool = False,
    seed: int | None = None,
) -> Any:
    """Build a provider generation config with optional project rules and seed forwarding."""
    config_kwargs: Dict[str, Any] = {
        "thinking_level": thinking_level,
        "json_schema": json_schema,
        "system_instruction": append_project_rules(system_instruction, project_rules),
        "flex_mode": flex_mode,
    }
    if seed is not None:
        config_kwargs["seed"] = seed
    return provider.build_generation_config(**config_kwargs)


def configure_utf8_stdio() -> None:
    """Force UTF-8 console output when the runtime supports reconfiguration."""
    for stream_name in ("stdout", "stderr"):
        reconfigure = getattr(getattr(sys, stream_name, None), "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def model_configuration(
    provider: TranslationProvider,
    model: str,
    *,
    flex_mode: bool,
    thinking_level: str | None,
    seed: int | None,
    parallel_requests: int,
    batch_size: int,
    limits_mode: str,
) -> tuple[tuple[str, Any], ...]:
    return (
        ("Provider", provider.name),
        ("Model", model),
        ("Flex mode", "yes" if flex_mode and getattr(provider, "supports_flex_mode", False) else "no"),
        ("Thinking level", thinking_level or "provider default"),
        ("Seed", seed if seed is not None else "none"),
        ("Parallel requests", parallel_requests),
        ("Batch size", batch_size),
        ("Limits mode", limits_mode),
    )


def write_json_report(out_path: str, payload: dict[str, Any]) -> None:
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def print_startup_configuration(*entries: tuple[str, Any]) -> None:
    """Print a stable label/value summary for task startup diagnostics."""
    print("Startup configuration:")
    for label, value in entries:
        print(f"  {label}: {value}")


__all__ = [
    "TaskRuntimeContext",
    "build_provider_generation_config",
    "build_task_runtime_context",
    "configure_utf8_stdio",
    "model_configuration",
    "print_startup_configuration",
    "write_json_report",
]
