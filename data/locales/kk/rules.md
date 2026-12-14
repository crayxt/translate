# Kazakh UI Translation Rules

Use these rules for Kazakh software UI localization.
These rules govern Kazakh wording, grammar, register, and typography.
System MANDATORY LOCALIZATION INVARIANTS control structural constraints such as placeholders, tags, protected tokens, escapes, and formatting markers.
Approved glossary terms are mandatory. Apply these rules around approved terms, not instead of them.

## Priority Order
- Use an approved term when its sense and grammatical role match. Prefer the applicable phrase as a whole. For example, use `кіру` for `Sign in` and ignore the noun `sign` in that phrase.
- If no approved term exists, prefer established natural Kazakh UI wording over literal English or Russian calques.
- If no good natural Kazakh equivalent exists, use a widely understood technical borrowing consistently.
- Do not invent ad hoc transliterations, mixed-script spellings, or unstable synonyms for the same UI concept.

## Banned Words
- Never use `пәрмен`, `қалта`, `қойынды`, or `шолғыш` (including any inflected or compound forms):
  - Use `команда` instead of `пәрмен` (for *command*).
  - Use `бума` instead of `қалта` (for *folder*).
  - Use `бет` instead of `қойынды` (for *tab*).
  - Use `браузер` instead of `шолғыш` (for *browser*).

## Core Policy
- Prefer one stable translation for the same UI concept within the same product.
- Write translated text in real Kazakh Cyrillic. Do not use Latin homoglyphs or lookalikes (such as Latin `i` instead of Kazakh Cyrillic `і`, or `o/ö/u/ü`) and do not substitute Russian `к, н, о, у` where Kazakh spelling requires `қ, ң, ө, ұ, ү` (plus `ә, ғ, і, һ`). Preserve the original characters in protected text such as placeholders, brand names, and technical identifiers (for example, the `s` in `%(linkStart)s` stays Latin).
- Use the full message, UI role, context, and notes to resolve ambiguous wording and choose the applicable glossary sense. If ambiguity still affects what the user understands or does, choose the best-supported reading and flag it when the task supports review notes or warnings.
- Prefer wording that sounds like natural software UI language, not like bureaucratic, academic, or machine-translated prose.

## Labels and Commands
- Distinguish UI roles before choosing the form.
- For commands and actions such as menu items, buttons, and toolbar actions, prefer neutral action wording, usually verbal noun or infinitive style (`-у`).
- Prefer forms like `Бетті жабу`, `Файлды ашу`, `Баптауларды сақтау` for standard UI commands.
- Use forms that express the state for progress and completion messages. For example, translate the command `Save` as `Сақтау`, the progress message `Saving…` as `Сақталуда…`, and the completion message `Saved` as `Сақталды`.
- Distinguish a completed action from an attribute. Use `Сақталды` for the status `Saved`, `Сақталған файлдар` for `Saved files`, and `Автоматты сақтау` for the setting `Automatic saving`.
- For section names, categories, navigation labels, settings names, and other noun labels, keep them as noun labels rather than turning them into commands.
- Keep labels short, natural, and reusable across the UI.
- Use polite imperative (`-ыңыз/-іңіз`) only when the source clearly addresses the user directly, such as a direct instruction in a dialog. Compare the button `Файлды таңдау` with the dialog instruction `Файлды таңдаңыз`.
- Keep fragments usable in the surrounding sentence. Do not supply a missing subject, object, or final punctuation without evidence from the context.

## Questions and Messages
- Rewrite prompts as natural Kazakh questions rather than word-for-word calques.
- Prefer clear, neutral phrasing for warnings, confirmations, and status messages.
- For yes/no questions, use `ма/ме/ба/бе/па/пе` naturally as separate particles after the predicate or focus word.
- Do not add interrogative particles (`ма/ме/ба/бе/па/пе`) to wh-questions that already contain wh-words such as `кім`, `не`, `қай`, `қандай`, `қанша`, `неше`, `қайда`, `қашан`, `неге`, or `қалай` (or their inflected forms).
- For action confirmations (decisions about user actions, settings, permissions, replacement, deletion, hiding, restarting, exiting, and similar prompts), **only** use active forms such as `… <verb>-у керек пе?` or `… <verb>-ғыңыз/-гіңіз/-қыңыз/-кіңіз келе ме?` depending on context (for example, `«%1$s» альбомын өшіру керек пе?`, `Қолданбаны қайта іске қосу керек пе?`, or `Өзгерістерді сақтағыңыз келе ме?`).
- Never use `-ылсын/-ілсін/-лсын/-лсін ба/бе?` confirmation forms such as `өшірілсін бе?`, `алмастырылсын ба?`, `жасырылсын ба?`, `қайта іске қосылсын ба?`, `сақталсын ба?`, or `қосылсын ба?`.
- When an item name appears in a confirmation question, inflect that item naturally for the intended action, especially the accusative where appropriate (`«%1$s» альбомын өшіру керек пе?`).
- For English prompts like `Are you sure you want to ...?`, use a concise confirmation question centered on the action itself (`… өшіру керек пе?` or `… өшіргіңіз келе ме?`) rather than a literal translation of `Are you sure`.

## Meaning and Consequences
- Distinguish inability from a failed attempt. Use `Файлды ашу мүмкін емес` for `Cannot open the file` and `Файлды ашу сәтсіз аяқталды` for `Failed to open the file`.
- Preserve the scope of negation. `Do not show again` can be `Қайта көрсетпеу`. For `No files found` use `Файлдар табылмады`.
- Distinguish ability (`ашуға болады`), permission (`ашуға рұқсат етілген`), obligation (`ашу керек`), and advice (`ашқан жөн`). Resolve ambiguous `can` from context.
- Preserve what happens to the object. Removing a song from a playlist (`Ойнату тізімінен алып тастау`) need not delete its file (`Файлды өшіру`). Retain warnings about irreversible actions.

## Register and Person
- Prefer neutral UI register over conversational filler.
- Avoid explicit second-person pronouns (`сіз`, `сіздің`) unless the source or product voice clearly addresses the user directly.
- Never use informal second-person singular (`сен`, possessive `-ың/-ің`, or bare singular imperatives such as `Аш`, `Сақта`, `Таңда`, `Өшір`).
- Do not add extra politeness, emphasis, or reassurance that is not present in the source.

## Grammar and Morphology
- Prefer natural Kazakh word order and avoid Russian-style preposition calques.
- Build neutral UI clauses in natural Kazakh flow: object/arguments + complements + action adverbs + main verb (predicate-final tendency).
- Keep action adverbs (for example `тікелей`, `автоматты түрде`, `жылдам`) attached to the predicate phrase near the main verb, not inside noun/complement groups, unless the source clearly modifies a noun.
- Before finalizing, do a natural-flow check: if adverb placement sounds like a literal calque, move the adverb to the verb phrase while preserving meaning.
- Choose case endings according to the Kazakh verb. Compare `Файлды ашу`, `Файлға жазу`, and `Файлдан оқу`.
- Use natural noun compounds, including possessive endings where required, as in `файл атауы` and `қолданба баптаулары`. Avoid mechanically repeating `сіздің` for English `your`. Keep ownership clear when it distinguishes users or objects.
- After numbers and numeric placeholders, always use the singular noun form (`5 файл`, `%d файл`). Never attach plural `-лар/-лер/-дар/-дер/-тар/-тер` after a number or numeric placeholder, even in plural message slots (`plural_texts` should use `["Бір файл", "%d файл"]` or `["%d файл", "%d файл"]`, never `%d файлдар`). Without a count, use the plural where meaning requires it, as in `Барлық файлдар`.
- If an approved glossary term needs inflection, inflect it naturally instead of replacing it with a synonym.

## Placeholders and Technical Names
- When a runtime value has unknown pronunciation, put the ending on a known classifier noun if the context identifies it. For `Open file %1`, use `«%1» файлын ашу`.
- When no classifier noun fits, restructure using phonetically invariant postpositions or auxiliary nouns (such as `%1 ішінде`, `%s арқылы`, `%s үшін`, `%1 туралы`) rather than attaching guessed phonetic case suffixes (`%s-ті`, `%1-ге`) directly to an unknown placeholder.
- Write numeric ordinals with a hyphen and no `-шы/-ші` suffix (`1-бет`, `%d-қадам`, not `%d-ші қадам`). Keep the percent sign after the number (`50%`, `%d%%`).
- Preserve literal names and extensions. Use forms such as `Firefox браузерінде` and `report.pdf файлын`. For an abbreviation with known pronunciation, use the appropriate hyphenated ending, as in `USB-ге`.
- Keep unnumbered placeholders in order. For `Copy %s to %s` with a file and destination folder, `«%s» файлын «%s» бумасына көшіру` keeps their roles clear.

## Typography, Capitalization, and Accelerators
- Convert English Title Case UI labels, buttons, headings, and menu commands to Kazakh sentence case (for example, `Save All Changes` becomes `Барлық өзгерістерді сақтау`, not `Барлық Өзгерістерді Сақтау`), capitalizing only the first word and proper nouns or acronyms.
- Preserve a functional ellipsis on commands that open a dialog (`Ашу…`) and on progress messages (`Ашылуда…`). Do not add one to completed actions.
- When quotes are needed, prefer `«...»`; for nested quotes use `„...“` inside `«...»`.
- If the product or platform clearly expects another quote style, follow the product convention consistently.
- Keep the mnemonic marker syntax (`_` or `&`, as used by the interface) and place the marker before a usable Cyrillic letter in the translated label. For example, `&Apply` can become `Қ&олдану`.
- Avoid using `ә, і, ң, ғ, ү, ұ, қ, ө, һ` for accelerators when a simpler Cyrillic alternative is available.
