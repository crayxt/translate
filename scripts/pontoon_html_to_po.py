from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup
import polib


ARIA_MESSAGE_RE = re.compile(
    r'Select\s+"\u2068(?P<message>.*?)\u2069"\s+for translation\.',
    re.DOTALL,
)
MESSAGE_HEAD_RE = re.compile(r"^(?P<id>[-\w]+)\s*=\s*(?P<value>.*)$")
ATTRIBUTE_RE = re.compile(r"^\s*\.(?P<name>[-\w]+)\s*=\s*(?P<value>.*)$")
SELECTOR_VARIANT_RE = re.compile(r"^\s*\*?\[(?P<key>[^\]]+)\]\s+(?P<value>.+?)\s*$")
AMO_VARIANT_RE = re.compile(r"^\s*(?P<key>\*|[\w-]+)\s+\{\{(?P<value>.*?)\}\}\s*$")


@dataclass(frozen=True)
class ExtractedMessage:
    context: str
    source: str
    fluent: str


def _extract_fluent_block(label: str) -> str | None:
    match = ARIA_MESSAGE_RE.search(label)
    if not match:
        return None
    return match.group("message").strip()


def _append_pattern_entries(
    entries: list[ExtractedMessage],
    *,
    context: str,
    pattern_lines: list[str],
    fluent: str,
) -> None:
    cleaned_lines = [line.rstrip() for line in pattern_lines if line.strip()]
    if not cleaned_lines:
        return

    variants = [
        (match.group("key").strip(), match.group("value").strip())
        for line in cleaned_lines
        if (match := SELECTOR_VARIANT_RE.match(line))
    ]
    if variants:
        for key, value in variants:
            entries.append(ExtractedMessage(f"{context}[{key}]", value, fluent))
        return

    source = "\n".join(line.strip() for line in cleaned_lines).strip()
    if source:
        entries.append(ExtractedMessage(context, source, fluent))


def _parse_fluent_block(block: str) -> list[ExtractedMessage]:
    lines = block.splitlines()
    if not lines:
        return []

    head = MESSAGE_HEAD_RE.match(lines[0])
    if not head:
        variants = [
            (match.group("key").strip(), match.group("value").strip())
            for line in lines
            if (match := AMO_VARIANT_RE.match(line))
        ]
        if variants:
            entries: list[ExtractedMessage] = []
            for key, value in variants:
                variant_key = "other" if key == "*" else key
                entries.append(ExtractedMessage(f"[{variant_key}]", value, block))
            return entries

        source = block.strip()
        return [ExtractedMessage("", source, block)] if source else []

    message_id = head.group("id")
    head_value = head.group("value").strip()
    entries: list[ExtractedMessage] = []
    current_attr: str | None = None
    current_lines: list[str] = []

    def flush_attr() -> None:
        nonlocal current_attr, current_lines
        if current_attr is not None:
            _append_pattern_entries(
                entries,
                context=f"{message_id}.{current_attr}",
                pattern_lines=current_lines,
                fluent=block,
            )
        current_attr = None
        current_lines = []

    if head_value:
        _append_pattern_entries(
            entries,
            context=message_id,
            pattern_lines=[head_value],
            fluent=block,
        )

    top_continuation: list[str] = []
    for line in lines[1:]:
        attr = ATTRIBUTE_RE.match(line)
        if attr:
            if current_attr is None:
                top_continuation = [item for item in top_continuation if item.strip()]
                if top_continuation and not head_value:
                    _append_pattern_entries(
                        entries,
                        context=message_id,
                        pattern_lines=top_continuation,
                        fluent=block,
                    )
                    top_continuation = []
            flush_attr()
            current_attr = attr.group("name")
            current_lines = [attr.group("value").strip()]
            continue

        if current_attr is not None:
            current_lines.append(line)
        elif not head_value:
            top_continuation.append(line)

    flush_attr()
    if top_continuation and not head_value:
        _append_pattern_entries(
            entries,
            context=message_id,
            pattern_lines=top_continuation,
            fluent=block,
        )

    return entries


def extract_messages(html: str) -> list[ExtractedMessage]:
    soup = BeautifulSoup(html, "html.parser")
    entries: list[ExtractedMessage] = []
    seen: set[tuple[str, str]] = set()

    for item in soup.select("li.entity"):
        block = _extract_fluent_block(item.get("aria-label", ""))
        if not block:
            continue
        for entry in _parse_fluent_block(block):
            key = (entry.context, entry.source)
            if key in seen:
                continue
            seen.add(key)
            entries.append(entry)

    return entries


def write_po(entries: list[ExtractedMessage], output_path: Path) -> None:
    po = polib.POFile()
    po.metadata = {
        "Project-Id-Version": "Pontoon HTML extract",
        "Report-Msgid-Bugs-To": "",
        "POT-Creation-Date": "",
        "PO-Revision-Date": "",
        "Last-Translator": "",
        "Language-Team": "",
        "Language": "kk",
        "MIME-Version": "1.0",
        "Content-Type": "text/plain; charset=UTF-8",
        "Content-Transfer-Encoding": "8bit",
    }

    for entry in entries:
        po.append(
            polib.POEntry(
                msgctxt=entry.context or None,
                msgid=entry.source,
                msgstr="",
            )
        )

    po.save(str(output_path))


def convert(input_path: Path, output_path: Path) -> int:
    html = input_path.read_text(encoding="utf-8")
    entries = extract_messages(html)
    write_po(entries, output_path)
    return len(entries)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert a Pontoon inspector HTML fragment into an untranslated PO file."
    )
    parser.add_argument("input", type=Path, help="Pontoon HTML fragment copied from inspector")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output PO path. Defaults to <input-stem>.po beside the input file.",
    )
    args = parser.parse_args()

    output_path = args.output or args.input.with_suffix(".po")
    count = convert(args.input, output_path)
    print(f"Extracted {count} PO entries.")
    print(f"Saved file: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
