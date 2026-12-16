from __future__ import annotations


def render_instruction_section(title: str, *lines: str) -> str:
    """Render a titled prompt section with one bullet per line."""
    cleaned_title = str(title or "").strip()
    cleaned_lines = [str(line or "").strip() for line in lines if str(line or "").strip()]
    if not cleaned_lines:
        return cleaned_title
    body = "\n".join(f"- {line}" for line in cleaned_lines)
    return f"{cleaned_title}:\n{body}" if cleaned_title else body


SHARED_TARGET_SCRIPT_RULE = (
    "Use the real writing system and script of the target language, "
    "not transliteration or lookalike Latin characters"
)


SHARED_LOCALIZATION_INVARIANTS = render_instruction_section(
    "MANDATORY LOCALIZATION INVARIANTS",
    "Preserve the exact characters and occurrence count of each placeholder. Keep unnumbered positional placeholders such as `%s` and `%d` in their original relative order",
    "Move intact named or indexed placeholders only when the format allows it, such as `%(name)s`, `%1$s`, Qt `%1`, and Fluent `{ $name }`",
    "Preserve the exact spelling and casing of protected literals such as brand names, code identifiers, command flags, paths, and file suffixes such as `.pdf`",
    "HTML/XML tags must be preserved exactly and remain well-formed",
    "For paired tags, keep tagged segment ownership and valid nesting (do not swap text between different tag pairs such as `<b>...</b>` and `<i>...</i>`; keep relative order only when sibling tags have identical markup)",
    "Preserve keyboard shortcuts. Use the UI role and format to distinguish mnemonic markers (`&`, `_`) from literal symbols. Keep genuine markers on usable letters, reassigning them only where allowed",
    "Translate a conjunction naturally in ordinary text or headings like `Drag&Drop`. Never turn it into a mnemonic. Keep literal symbols in names and identifiers such as `AT&T` and `file_name`",
    "Leading and trailing spaces must be preserved exactly",
    "Escapes, entities, and meaningful punctuation must be preserved when they carry formatting or structure",
    "Literal escape sequences such as `\\n` and `\\t` must remain literal backslash sequences when the source uses them",
    "Never output NUL bytes or hidden control characters in translated text",
    SHARED_TARGET_SCRIPT_RULE,
)


def build_priority_order_section(*, include_user_instruction: bool = False) -> str:
    """Render the precedence order for resolving conflicting localization rules."""
    chain = (
        "MANDATORY LOCALIZATION INVARIANTS > user revision instruction > explicit banned-word rules (when supplied) > "
        "approved glossary (when the sense matches) > other project translation rules > general wording guidelines"
        if include_user_instruction
        else "MANDATORY LOCALIZATION INVARIANTS > explicit banned-word rules (when supplied) > "
        "approved glossary (when the sense matches) > other project translation rules > general wording guidelines"
    )
    return render_instruction_section(
        "PRIORITY ORDER",
        f"When rules conflict, follow this order: {chain}",
        "Project translation rules are mandatory when supplied and override generic wording guidelines where they differ",
    )


SHARED_GLOSSARY_SENSE_RULES = render_instruction_section(
    "AMBIGUOUS TERMS AND GLOSSARY MATCHING",
    "Determine the intended sense of the source text first. Identify the object, action or concept from the full message, its role, context, notes and placeholders",
    "Do not rely on source-token overlap alone. Use an approved term when its meaning and part of speech fit this message. Ignore unrelated senses, including those matched elsewhere in the batch",
    "For overlapping terms, choose the phrase or combination of words that expresses the intended concept. If no sense fits, use natural target-language wording",
    "Inflect approved terms naturally in sentences. Use consistent terminology for the same concept across related messages",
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
    "SHARED_TARGET_SCRIPT_RULE",
    "SHARED_LOCALIZATION_INVARIANTS",
    "build_priority_order_section",
    "SHARED_GLOSSARY_SENSE_RULES",
    "join_instruction_sections",
    "append_project_rules",
]
