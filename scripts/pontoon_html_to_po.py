from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from html.parser import HTMLParser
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
    source = "\n".join(line.strip() for line in pattern_lines).strip()
    if not source:
        return

    # Split a simple select expression only after collecting its complete pattern.
    # Keep nested or compound expressions intact instead of discarding text.
    selector = re.fullmatch(r"([^{}]*)\{[^{}]*?->\s*(.*?)\s*\}([^{}]*)", source, re.S)
    if not selector or source.count("->") != 1:
        entries.append(ExtractedMessage(context, source, fluent))
        return
    prefix, body, suffix = selector.groups()

    variants: list[tuple[str, list[str]]] = []
    for line in body.splitlines():
        match = SELECTOR_VARIANT_RE.match(line)
        if match:
            variants.append((match["key"].strip(), [match["value"]]))
        elif variants:
            variants[-1][1].append(line)
        else:
            break
    if variants:
        for key, lines in variants:
            value = prefix + "\n".join(lines).strip() + suffix
            entries.append(ExtractedMessage(f"{context}[{key}]", value, fluent))
        return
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
    entries: list[ExtractedMessage] = []
    context = message_id
    pattern = [head.group("value")]
    for line in lines[1:]:
        attr = ATTRIBUTE_RE.match(line)
        if attr:
            _append_pattern_entries(entries, context=context, pattern_lines=pattern, fluent=block)
            context = f"{message_id}.{attr['name']}"
            pattern = [attr["value"]]
        else:
            pattern.append(line)
    _append_pattern_entries(entries, context=context, pattern_lines=pattern, fluent=block)
    return entries


class _EntityParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.labels: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "li":
            attributes = dict(attrs)
            if "entity" in (attributes.get("class") or "").split():
                self.labels.append(attributes.get("aria-label") or "")


def extract_messages(html: str) -> list[ExtractedMessage]:
    parser = _EntityParser()
    parser.feed(html)
    parser.close()
    entries: list[ExtractedMessage] = []
    seen: set[tuple[str, str]] = set()

    for label in parser.labels:
        block = _extract_fluent_block(label)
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
