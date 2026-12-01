import tempfile
import unittest
from pathlib import Path

from core.formats.ts import load_ts
from core.formats.base import EntryStatus, select_work_items


class TsScopeTests(unittest.TestCase):
    def test_untranslated_scope_includes_empty_and_incomplete_ts_translations(self):
        messages = [
            '<source>Empty</source><translation type="unfinished"/>',
            '<source>Missing</source>',
            '<source>Whitespace</source><translation type="unfinished">  </translation>',
            '<source>Partial</source><translation type="unfinished">'
            '<numerusform>One</numerusform><numerusform/></translation>',
            '<source>Draft</source><translation type="unfinished">Text</translation>',
            '<source>Done</source><translation>Text</translation>',
        ]
        xml = '<TS><context><name>Main</name>'
        for index, message in enumerate(messages):
            numerus = ' numerus="yes"' if index == 3 else ''
            xml += f'<message{numerus}>{message}</message>'
        xml += '</context></TS>'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sample.ts'
            path.write_text(xml, encoding='utf-8')
            entries, _, _ = load_ts(str(path))

        self.assertEqual(
            [entry.status for entry in entries],
            [EntryStatus.UNTRANSLATED] * 4 + [EntryStatus.FUZZY, EntryStatus.TRANSLATED],
        )
        self.assertEqual(
            [entry.msgid for entry in select_work_items(entries, translation_scope='untranslated')],
            ['Empty', 'Missing', 'Whitespace', 'Partial'],
        )
