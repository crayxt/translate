from __future__ import annotations

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import polib


XML_NS = "http://www.w3.org/XML/1998/namespace"


def _add_tuv(parent: ET.Element, lang: str, text: str) -> None:
    tuv = ET.SubElement(parent, "tuv", {f"{{{XML_NS}}}lang": lang})
    seg = ET.SubElement(tuv, "seg")
    seg.text = text


def po_to_tmx(po: polib.POFile, output_path: Path, source_lang: str, target_lang: str) -> int:
    root = ET.Element("tmx", {"version": "1.4"})
    ET.SubElement(
        root,
        "header",
        {
            "creationtool": "Excel2TMX",
            "creationtoolversion": "1.0",
            "datatype": "PlainText",
            "segtype": "sentence",
            "adminlang": source_lang,
            "srclang": source_lang,
            "o-tmf": "ABCTransMem",
        },
    )
    body = ET.SubElement(root, "body")

    count = 0
    for entry in po:
        if entry.obsolete or "fuzzy" in entry.flags:
            continue
        pairs = []
        if entry.msgid_plural:
            pairs = [
                (entry.msgid if int(index) == 0 else entry.msgid_plural, target)
                for index, target in sorted(entry.msgstr_plural.items(), key=lambda item: int(item[0]))
            ]
        else:
            pairs = [(entry.msgid, entry.msgstr)]

        for source, target in pairs:
            if not source or not target or source == target:
                continue
            tu = ET.SubElement(body, "tu")
            _add_tuv(tu, source_lang, source)
            _add_tuv(tu, target_lang, target)
            count += 1

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    with output_path.open("wb") as handle:
        handle.write(b'<?xml version="1.0" encoding="utf-8"?>\n')
        tree.write(handle, encoding="utf-8", xml_declaration=False, short_empty_elements=False)
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert PO to TMX.")
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--source-lang", default="en-US")
    parser.add_argument("--target-lang")
    args = parser.parse_args(argv)

    po = polib.pofile(str(args.input))
    target_lang = args.target_lang or po.metadata.get("Language")
    if not target_lang:
        raise SystemExit("ERROR: pass --target-lang or set Language in the PO header")

    output_path = args.output or args.input.with_suffix(".tmx")
    count = po_to_tmx(po, output_path, args.source_lang, target_lang)
    print(f"Converted {count} translation units.")
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
