"""Unit tests for the pure helper functions in scripts/prepare_data.py.

Kept separate from the data pipeline so that the parsing/filtering logic can be
verified without PyMuPDF or the real datasets.
"""
import unittest

from scripts.prepare_data import parse_list_field, safe_name


class TestParseListField(unittest.TestCase):
    def test_int_list(self):
        self.assertEqual(parse_list_field("[0, 3, 7]"), [0, 3, 7])

    def test_string_list(self):
        self.assertEqual(parse_list_field("['Text', 'Table']"), ["Text", "Table"])

    def test_empty_list(self):
        self.assertEqual(parse_list_field("[]"), [])

    def test_none(self):
        self.assertEqual(parse_list_field(None), [])

    def test_plain_string_fallback(self):
        self.assertEqual(parse_list_field("Text"), ["Text"])

    def test_already_list(self):
        self.assertEqual(parse_list_field([1, 2]), [1, 2])


class TestSafeName(unittest.TestCase):
    def test_strips_separators(self):
        self.assertEqual(safe_name("a/b\\c.v2.pdf"), "a_b_c.v2.pdf")

    def test_truncates(self):
        self.assertLessEqual(len(safe_name("x" * 500)), 120)


if __name__ == "__main__":
    unittest.main()
