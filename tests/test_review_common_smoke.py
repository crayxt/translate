import unittest

from core import review_common


class ReviewCommonSmokeTests(unittest.TestCase):
    def test_json_load_maybe_supports_fenced_json(self):
        payload = review_common.json_load_maybe("```json\n{\"a\": 1}\n```")
        self.assertEqual(payload, {"a": 1})

    def test_plural_key_sort_key_prefers_numeric_order(self):
        values = ["10", "2", "x"]
        ordered = sorted(values, key=review_common.plural_key_sort_key)
        self.assertEqual(ordered, ["2", "10", "x"])


if __name__ == "__main__":
    unittest.main()
