# Kazakh UI Translation Rules

## Banned Words
Never use these stems in any inflected or compound form:
- `пәрмен` → use `команда` (*command*)
- `қалта` → use `бума` (*folder*)
- `қойынды` → use `бет` (*tab*)
- `шолғыш` → use `браузер` (*browser*)

## Script and Word Choice
- Use real Kazakh Cyrillic, including `ә, ғ, і, ң, қ, ө, ұ, ү, һ` where required. Watch for Latin lookalikes such as `i` in place of `і`.
- Prefer established Kazakh UI wording. Avoid literal English or Russian calques and bureaucratic prose. Where no established equivalent exists, use a widely understood technical borrowing consistently.

## Commands, Labels, and States
- Commands and actions (menus, buttons, toolbars) use the verbal noun in `-у`: `Файлды ашу`, `Бетті жабу`, `Баптауларды сақтау`.
- Express ongoing, completed, and attribute forms distinctly: command `Save` → `Сақтау`, progress `Saving…` → `Сақталуда…`, status `Saved` → `Сақталды`, attribute `Saved files` → `Сақталған файлдар`, setting `Automatic saving` → `Автоматты сақтау`.
- Keep section names, categories, navigation items, and setting names as noun labels, not commands.
- Use the polite imperative (`-ыңыз/-іңіз`) only for direct user instructions (e.g. in a dialog): button `Файлды таңдау`, instruction `Файлды таңдаңыз`.
- Keep sentence fragments usable in context without inventing missing subjects, objects, or final punctuation.

## Questions and Confirmations
- Form yes/no questions with separate particles `ма/ме/ба/бе/па/пе` after the predicate or focus word. Never add them when a question word is present (`кім`, `не`, `қай`, `қандай`, `қанша`, `неше`, `қайда`, `қашан`, `неге`, `қалай`, or inflected forms).
- Phrase action confirmations only as `… <verb>-у керек пе?` (default for neutral action prompts) or `… <verb>-ғыңыз/-гіңіз/-қыңыз/-кіңіз келе ме?` (when asking what the user wants): `«%1$s» альбомын өшіру керек пе?`, `Қолданбаны қайта іске қосу керек пе?`, `Өзгерістерді сақтағыңыз келе ме?`. Translate `Are you sure you want to …?` directly into this form; dropping `Are you sure` is intended and is not an omission of meaning.
- Never use passive optative confirmations (`-ылсын/-ілсін/-лсын/-лсін ба/бе?`) such as `өшірілсін бе?`, `сақталсын ба?`, or `қосылсын ба?`.

## Meaning and Modality
- Distinguish inability from a failed attempt: `Cannot open the file` → `Файлды ашу мүмкін емес`; `Failed to open the file` → `Файлды ашу сәтсіз аяқталды`.
- Preserve negation scope: `Do not show again` → `Қайта көрсетпеу`; `No files found` → `Файлдар табылмады`.
- Distinguish ability (`ашуға болады`), permission (`ашуға рұқсат етілген`), obligation (`ашу керек`), and advice (`ашқан жөн`).
- Distinguish removing from a list or view (`Ойнату тізімінен алып тастау`) from deleting data (`Файлды өшіру`).

## Register and Person
- Avoid `сіз` and `сіздің` unless the source directly addresses the user. Do not translate every English `your` as `сіздің`; use possessive endings only where ownership matters.
- Never use informal singular forms: `сен`, informal possessive `-ың/-ің` without `-ыз/-із`, or bare imperatives (`Аш`, `Сақта`, `Таңда`, `Өшір`).

## Natural Kazakh Prose
- In help text, use direct verbs and natural Kazakh clauses. Keep verbal nouns for command labels. Avoid stacks of verbal nouns, unnecessary auxiliaries, possessive chains and repeated conjunctions.
- Avoid repeated `үшін` in nested clauses. Prefer `Тілді қайта қолдану үшін сақтап қойыңыз`.
- Keep a referenced UI label intact and put the case ending on a suitable noun where needed: `Кесте мәзірін таңдаңыз`, `Ашу батырмасын шертіңіз`. Keep that noun outside any markup enclosing the label.

## Grammar
- Use predicate-final Kazakh word order and avoid Russian preposition calques. Place action adverbs (`тікелей`, `автоматты түрде`, `жылдам`) next to the main verb unless modifying a noun.
- Assign case endings by the Kazakh verb (`Файлды ашу`, `Файлға жазу`, `Файлдан оқу`) and form natural possessive noun compounds (`файл атауы`, `қолданба баптаулары`).
- Use the singular noun after numbers and numeric placeholders (`5 файл`, `%d файл`, never `%d файлдар`); use plural without a count when meaning requires it (`Барлық файлдар`). In plural messages, match each slot's required placeholders: use `%d файл` in slots with a numeric placeholder or single-slot Kazakh PO, and `Бір файл` only when a singular/`one` slot has no numeric placeholder.
- Lowercase month, weekday, and language names unless sentence-initial: `қаңтар`, `дүйсенбі`, `қазақ тілі`.

## Placeholders, Names, and Suffixes
- Never attach a guessed case suffix directly to an unknown placeholder. Put the ending on a classifier noun (`«%1» файлын ашу`; `Copy %s to %s` → `«%s» файлын «%s» бумасына көшіру`) or use an invariant postposition (`%1 ішінде`, `%s арқылы`, `%s үшін`, `%1 туралы`).
- For known names and abbreviations, choose suffixes by the last pronounced syllable, attached via a classifier noun or hyphen: `Firefox браузерінде`, `report.pdf файлын`, `USB-ге`.
- Write numeric ordinals with a hyphen and no `-шы/-ші` suffix (`1-бет`, `%d-қадам`). Keep `%` after the number (`50%`, `%d%%`).

## Typography and Accelerators
- Use sentence case (capitalize only the first word, proper nouns, and acronyms): `Save All Changes` → `Барлық өзгерістерді сақтау`.
- Use `«...»` quotes (and `„...“` when nested) instead of `"..."` or `'...'`, except inside escapes, entities, code, protected literals, or an established product quote convention.
- Preserve the source ellipsis (`…` or `...`) on dialog-opening commands (`Ашу…`) and progress messages (`Ашылуда…`); never add one to completed states.
- For genuine keyboard accelerators, prefer a letter other than `ә, і, ң, ғ, ү, ұ, қ, ө, һ` when available: `&Apply` → `Қ&олдану`.
