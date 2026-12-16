# Kazakh UI Translation Rules

These rules cover Kazakh wording, grammar, register, and typography for software UI.
Structural constraints (placeholders, tags, protected tokens, escapes, mnemonic markers) are defined separately and always take priority.
Where a rule below conflicts with a generic wording requirement, follow the rule below.

## Banned Words
Never use these words, including any inflected or compound form:
- Use `команда` instead of `пәрмен` (for *command*).
- Use `бума` instead of `қалта` (for *folder*).
- Use `бет` instead of `қойынды` (for *tab*).
- Use `браузер` instead of `шолғыш` (for *browser*).

## Word Choice
- Without an approved term, prefer established natural Kazakh UI wording over literal English or Russian calques. If none exists, use a widely understood technical borrowing consistently.
- Do not invent ad hoc transliterations, mixed-script spellings, or unstable synonyms for the same UI concept.
- Write in real Kazakh Cyrillic. Do not use Latin lookalikes (such as Latin `i` instead of Cyrillic `і`, or `o/ö/u/ü`), never substitute Russian `к, н, о, у` where Kazakh spelling requires `қ, ң, ө, ұ, ү`, and keep `ә, ғ, і, һ` where required.
- Prefer natural software UI language over bureaucratic, academic, or machine-translated prose.

## Commands, Labels, and States
- Commands and actions (menu items, buttons, toolbar actions) use the neutral verbal noun in `-у`: `Файлды ашу`, `Бетті жабу`, `Баптауларды сақтау`.
- Progress and completion messages express state: command `Save` → `Сақтау`, progress `Saving…` → `Сақталуда…`, completion `Saved` → `Сақталды`.
- Distinguish a completed action from an attribute: status `Saved` → `Сақталды`, `Saved files` → `Сақталған файлдар`, setting `Automatic saving` → `Автоматты сақтау`.
- Section names, categories, navigation labels, and setting names stay noun labels, not commands.
- Use the polite imperative (`-ыңыз/-іңіз`) only when the source directly instructs the user, such as in a dialog: button `Файлды таңдау`, instruction `Файлды таңдаңыз`.
- Keep fragments usable in their surrounding sentence. Do not add a missing subject, object, or final punctuation without evidence from the context.

## Questions and Confirmations
- For yes/no questions, write `ма/ме/ба/бе/па/пе` as a separate particle after the predicate or focus word.
- Never add these particles to questions that already contain a question word such as `кім`, `не`, `қай`, `қандай`, `қанша`, `неше`, `қайда`, `қашан`, `неге`, or `қалай` (including inflected forms).
- Phrase action confirmations (delete, replace, hide, restart, exit, save, and similar) only as `… <verb>-у керек пе?` (default for neutral action prompts) or `… <verb>-ғыңыз/-гіңіз/-қыңыз/-кіңіз келе ме?` (when the source explicitly asks what the user wants): `«%1$s» альбомын өшіру керек пе?`, `Қолданбаны қайта іске қосу керек пе?`, `Өзгерістерді сақтағыңыз келе ме?`.
- Never use `-ылсын/-ілсін/-лсын/-лсін ба/бе?` forms such as `өшірілсін бе?`, `сақталсын ба?`, or `қосылсын ба?`.
- Translate `Are you sure you want to …?` as the plain confirmation of the action (`… өшіру керек пе?` or `… өшіргіңіз келе ме?`). Dropping `Are you sure` here is intended and is not an omission of meaning.

## Meaning and Consequences
- Distinguish inability from a failed attempt: `Cannot open the file` → `Файлды ашу мүмкін емес`, `Failed to open the file` → `Файлды ашу сәтсіз аяқталды`.
- Preserve the scope of negation: `Do not show again` → `Қайта көрсетпеу`, `No files found` → `Файлдар табылмады`.
- Distinguish ability (`ашуға болады`), permission (`ашуға рұқсат етілген`), obligation (`ашу керек`), and advice (`ашқан жөн`). Resolve ambiguous `can` from context.
- Preserve what happens to the object: removing a song from a playlist (`Ойнату тізімінен алып тастау`) is not deleting its file (`Файлды өшіру`). Keep warnings about irreversible actions.

## Register and Person
- Avoid `сіз` and `сіздің` unless the source clearly addresses the user directly. Do not translate every English `your` as `сіздің`; use a possessive noun phrase only when ownership matters.
- Never use informal singular forms: `сен`, the informal possessive `-ың/-ің` without `-ыз/-із`, or bare imperatives such as `Аш`, `Сақта`, `Таңда`, `Өшір`.
- Do not add politeness, emphasis, or reassurance that is not in the source.

## Grammar
- Use natural Kazakh word order with the predicate last, and avoid Russian-style preposition calques.
- Place action adverbs (`тікелей`, `автоматты түрде`, `жылдам`) next to the main verb, not inside a noun group, unless the source clearly modifies a noun.
- Choose case endings by the verb: `Файлды ашу`, `Файлға жазу`, `Файлдан оқу`.
- Use natural noun compounds with possessive endings where required: `файл атауы`, `қолданба баптаулары`.
- After a number or numeric placeholder, always use the singular noun: `5 файл`, `%d файл`, never `%d файлдар`. In plural messages, match each slot's required placeholders: use the counted form (such as `%d файл`) in every slot whose source uses a numeric placeholder or in single-slot Kazakh PO, and `Бір файл` only when a singular/`one` slot has no numeric placeholder in the source (such as `One file`). Without a count, use the plural where meaning requires it: `Барлық файлдар`.
- Write month, weekday, and language names in lowercase unless they start a sentence: `қаңтар`, `дүйсенбі`, `қазақ тілі`.

## Placeholders, Names, and Suffixes
- Do not attach a guessed case ending directly to a placeholder. Put the ending on a classifier noun when the context identifies one (`«%1» файлын ашу`), otherwise use an invariant postposition (`%1 ішінде`, `%s арқылы`, `%s үшін`, `%1 туралы`).
- For known names and abbreviations, choose the ending by the pronunciation of the last syllable and attach it to a classifier noun or with a hyphen: `Firefox браузерінде`, `report.pdf файлын`, `USB-ге`.
- Restructure freely around unnumbered placeholders while keeping their order: `Copy %s to %s` → `«%s» файлын «%s» бумасына көшіру`.
- Write numeric ordinals with a hyphen and no `-шы/-ші` suffix: `1-бет`, `%d-қадам`. Keep the percent sign after the number: `50%`, `%d%%`.

## Typography and Accelerators
- Kazakh uses sentence case. Capitalize only the first word, proper nouns, and acronyms: `Save All Changes` → `Барлық өзгерістерді сақтау`.
- Use `«...»` for quotation marks, with `„...“` for nested quotes, even when the source uses `"..."` or `'...'`. Keep the source quotes when they are escaped, written as entities, part of code or a protected literal, or when the product clearly uses another quote style.
- Keep the source's ellipsis character (`…` or `...`) on commands that open a dialog (`Ашу…`) and on progress messages (`Ашылуда…`). Do not add an ellipsis to completed actions.
- For accelerators, prefer a letter other than `ә, і, ң, ғ, ү, ұ, қ, ө, һ` when one is available: `&Apply` → `Қ&олдану`.
