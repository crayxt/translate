from __future__ import annotations

from typing import List, Tuple

from core.entries import is_non_empty_text
from core.formats.base import EntryStatus, FileKind, SaveFile, UnifiedEntry, build_output_path
from core.formats.strings import _detect_text_encoding, _write_text_with_encoding_fallback


def load_txt(file_path: str) -> Tuple[list[UnifiedEntry], SaveFile, str]:
    print(f"Processing TXT file: {file_path}")
    encoding = _detect_text_encoding(file_path)
    with open(file_path, "r", encoding=encoding) as handle:
        lines = handle.read().splitlines(keepends=True)

    entries: List[UnifiedEntry] = []
    for line_index, raw_line in enumerate(lines):
        text = raw_line.rstrip("\r\n")
        line_ending = raw_line[len(text):]
        is_translatable = bool(text.strip())
        status = EntryStatus.UNTRANSLATED if is_translatable else EntryStatus.SKIPPED

        def commit_line(entry: UnifiedEntry, idx: int = line_index, ending: str = line_ending) -> None:
            value = entry.msgid
            if entry.status in (EntryStatus.FUZZY, EntryStatus.TRANSLATED) and is_non_empty_text(entry.msgstr):
                value = entry.msgstr
            lines[idx] = f"{value}{ending}"

        entries.append(
            UnifiedEntry(
                file_kind=FileKind.TXT,
                msgid=text,
                msgstr="",
                msgctxt=f"line:{line_index + 1}",
                include_in_term_extraction=is_translatable,
                status=status,
                _commit_callback=commit_line,
            )
        )

    output_path = build_output_path(file_path, FileKind.TXT)

    def save_txt(destination: str = output_path) -> None:
        for entry in entries:
            entry.commit()
        _write_text_with_encoding_fallback(destination, "".join(lines), encoding, newline="")

    return entries, save_txt, output_path


def load_paired_txt(
    source_file: str,
    translated_file: str,
    *,
    output_path: str,
) -> Tuple[list[UnifiedEntry], SaveFile, str]:
    """Load paired line-oriented source and translated TXT files into UnifiedEntry items."""
    source_encoding = _detect_text_encoding(source_file)
    translated_encoding = _detect_text_encoding(translated_file)
    with open(source_file, "r", encoding=source_encoding) as handle:
        source_lines = handle.read().splitlines(keepends=True)
    with open(translated_file, "r", encoding=translated_encoding) as handle:
        translated_lines = handle.read().splitlines(keepends=True)

    if len(source_lines) != len(translated_lines):
        raise ValueError(
            "Paired .txt workflow requires the source and translated files to have the same number of lines."
        )

    entries: List[UnifiedEntry] = []
    for index, (source_raw, translated_raw) in enumerate(zip(source_lines, translated_lines)):
        source_text = source_raw.rstrip("\r\n")
        translated_text = translated_raw.rstrip("\r\n")
        ending = translated_raw[len(translated_text):]
        if not source_text.strip():
            status = EntryStatus.SKIPPED
        elif translated_text.strip():
            status = EntryStatus.TRANSLATED
        else:
            status = EntryStatus.UNTRANSLATED

        def commit_line(entry: UnifiedEntry, idx: int = index, line_ending: str = ending) -> None:
            translated_lines[idx] = f"{entry.msgstr}{line_ending}"

        entries.append(
            UnifiedEntry(
                file_kind=FileKind.TXT,
                msgid=source_text,
                msgstr=translated_text,
                msgctxt=f"line:{index + 1}",
                include_in_term_extraction=bool(source_text.strip()),
                status=status,
                _commit_callback=commit_line,
            )
        )

    def save_txt(destination: str = output_path) -> None:
        for entry in entries:
            entry.commit()
        _write_text_with_encoding_fallback(destination, "".join(translated_lines), translated_encoding, newline="")

    return entries, save_txt, output_path
