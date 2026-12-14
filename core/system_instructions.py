from __future__ import annotations


def render_instruction_section(title: str, *lines: str) -> str:
    """Render a titled prompt section with one bullet per line."""
    cleaned_title = str(title or "").strip()
    cleaned_lines = [str(line or "").strip() for line in lines if str(line or "").strip()]
    if not cleaned_lines:
        return cleaned_title
    body = "\n".join(f"- {line}" for line in cleaned_lines)
    return f"{cleaned_title}:\n{body}" if cleaned_title else body


SHARED_LOCALIZATION_INVARIANTS = render_instruction_section(
    "MANDATORY LOCALIZATION INVARIANTS",
    "Preserve the exact characters and occurrence count of each placeholder. Keep unnumbered positional placeholders such as `%s` and `%d` in their original relative order",
    "Move intact named or indexed placeholders only when the format allows it, such as `%(name)s`, `%1$s`, Qt `%1`, and Fluent `{ $name }`",
    "Preserve the exact spelling and casing of protected literals such as brand names, code identifiers, command flags, paths, and file suffixes such as `.pdf`",
    "HTML/XML tags must be preserved exactly and remain well-formed",
    "For paired tags, keep tagged segment ownership and valid nesting (do not swap text between different tag pairs such as `<b>...</b>` and `<i>...</i>`; keep relative order only when sibling tags have identical markup)",
    "Preserve explicit keyboard shortcuts and the format's mnemonic marker syntax (`_`, `&`). Place a mnemonic marker on a usable letter in the translated label when the format allows reassignment",
    "Leading and trailing spaces must be preserved exactly",
    "Escapes, entities, and meaningful punctuation must be preserved when they carry formatting or structure",
    "Literal escape sequences such as `\\n` and `\\t` must remain literal backslash sequences when the source uses them",
    "Never output NUL bytes or hidden control characters in translated text",
    "Approved vocabulary is mandatory when its sense matches the message; project rules are mandatory when supplied",
    "Use message context and notes to disambiguate meaning, UI role, and terminology whenever they are present",
)


SHARED_GLOSSARY_SENSE_RULES = render_instruction_section(
    "AMBIGUOUS TERMS AND GLOSSARY MATCHING",
    "Determine the intended sense of the source text from the full message, UI role, context, note, surrounding words, punctuation, and placeholders",
    "Treat approved glossary entries as applicable only when their meaning matches the current message",
    "Do not rely on source-token overlap alone when selecting, revising, or evaluating terminology",
    "If multiple glossary entries match the same source term, use the one whose meaning, part of speech, and context best fit the message",
    "If no glossary entry fits the intended sense, do not force an inappropriate glossary term",
)


def join_instruction_sections(*sections: str) -> str:
    """Join prompt sections with stable blank-line spacing."""
    return "\n\n".join(section.strip() for section in sections if str(section or "").strip())


def append_project_rules(system_instruction: str, project_rules: str | None) -> str:
    """Append optional project translation rules to a system instruction."""
    cleaned_rules = str(project_rules or "").strip()
    if not cleaned_rules:
        return str(system_instruction or "").strip()
    return join_instruction_sections(
        system_instruction,
        f"PROJECT TRANSLATION RULES:\n{cleaned_rules}",
    )


__all__ = [
    "render_instruction_section",
    "SHARED_LOCALIZATION_INVARIANTS",
    "SHARED_GLOSSARY_SENSE_RULES",
    "join_instruction_sections",
    "append_project_rules",
]
