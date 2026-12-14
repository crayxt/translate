from __future__ import annotations

from typing import Callable, Dict, List, Mapping, Tuple

from core.entries import (
    apply_translation_to_entry,
    build_entry_source_text,
    get_entry_prompt_context_and_note,
    plural_key_sort_key,
)
from core.formats.android_xml import load_android_xml, load_paired_android_xml
from core.formats.base import (
    DEFAULT_TRANSLATION_SCOPE,
    EntryStatus,
    FileKind,
    SaveFile,
    TRANSLATION_SCOPE_ALL,
    TRANSLATION_SCOPE_CHOICES,
    TRANSLATION_SCOPE_UNFINISHED,
    TRANSLATION_SCOPE_UNTRANSLATED,
    UnifiedEntry,
    build_output_path,
    detect_file_kind,
    select_work_items,
)
from core.formats.po import PO_WRAP_WIDTH, load_po
from core.formats.resx import ResxEntryAdapter, load_resx
from core.formats.strings import StringsEntryAdapter, load_strings
from core.formats.ts import TSEntryAdapter, load_ts
from core.formats.txt import load_paired_txt, load_txt
from core.formats.xliff import load_xliff

SingleFileLoader = Callable[[str], Tuple[List[UnifiedEntry], SaveFile, str]]

DEFAULT_SINGLE_FILE_LOADERS: Dict[FileKind, SingleFileLoader] = {
    FileKind.PO: load_po,
    FileKind.XLIFF: load_xliff,
    FileKind.TS: load_ts,
    FileKind.RESX: load_resx,
    FileKind.STRINGS: load_strings,
    FileKind.TXT: load_txt,
    FileKind.ANDROID_XML: load_android_xml,
}


def load_single_file(
    file_path: str,
    file_kind: FileKind,
    *,
    loaders: Mapping[FileKind, SingleFileLoader] | None = None,
) -> Tuple[List[UnifiedEntry], SaveFile, str]:
    """Load one localization file using the registered or caller-supplied format loader."""
    loader_map = loaders if loaders is not None else DEFAULT_SINGLE_FILE_LOADERS
    loader = loader_map.get(file_kind)
    if loader is None:
        raise ValueError(f"Unsupported file format: {file_kind.value}")
    return loader(file_path)


def pair_entries_by_context_or_index(
    source_entries: List[UnifiedEntry],
    translated_entries: List[UnifiedEntry],
    *,
    source_file: str,
    include_entry: Callable[[UnifiedEntry], bool],
) -> Tuple[List[Tuple[UnifiedEntry, UnifiedEntry, str]], List[str]]:
    """Pair translated entries against source entries by `msgctxt` or positional fallback."""
    buckets: Dict[str, List[UnifiedEntry]] = {}
    for index, source_entry in enumerate(source_entries):
        key = str(source_entry.msgctxt or "").strip() or f"index:{index}"
        buckets.setdefault(key, []).append(source_entry)

    pairs: List[Tuple[UnifiedEntry, UnifiedEntry, str]] = []
    missing_pairs = 0
    for index, translated_entry in enumerate(translated_entries):
        if not include_entry(translated_entry):
            continue
        key = str(translated_entry.msgctxt or "").strip() or f"index:{index}"
        bucket = buckets.get(key) or []
        if not bucket:
            missing_pairs += 1
            continue
        pairs.append((bucket.pop(0), translated_entry, key))

    warnings: List[str] = []
    if missing_pairs:
        warnings.append(
            f"Skipped {missing_pairs} translated entries with no matching source pair in {source_file}."
        )
    return pairs, warnings


__all__ = [
    "DEFAULT_SINGLE_FILE_LOADERS",
    "DEFAULT_TRANSLATION_SCOPE",
    "EntryStatus",
    "FileKind",
    "PO_WRAP_WIDTH",
    "ResxEntryAdapter",
    "SaveFile",
    "SingleFileLoader",
    "StringsEntryAdapter",
    "TRANSLATION_SCOPE_ALL",
    "TRANSLATION_SCOPE_CHOICES",
    "TRANSLATION_SCOPE_UNFINISHED",
    "TRANSLATION_SCOPE_UNTRANSLATED",
    "TSEntryAdapter",
    "UnifiedEntry",
    "apply_translation_to_entry",
    "build_entry_source_text",
    "build_output_path",
    "detect_file_kind",
    "get_entry_prompt_context_and_note",
    "load_android_xml",
    "load_paired_android_xml",
    "load_paired_txt",
    "load_po",
    "load_resx",
    "load_single_file",
    "load_strings",
    "load_ts",
    "load_txt",
    "load_xliff",
    "pair_entries_by_context_or_index",
    "plural_key_sort_key",
    "select_work_items",
]
