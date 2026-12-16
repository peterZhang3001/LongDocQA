import json
import tempfile
import unittest
from pathlib import Path

from src.utils import load_sample_ids


class TestLoadSampleIds(unittest.TestCase):
    def test_text_file_keeps_order_and_skips_comments(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ids.txt"
            p.write_text("# long-doc subset\nq1\n\nq2\n", encoding="utf-8")
            self.assertEqual(load_sample_ids(p), ["q1", "q2"])

    def test_json_object_and_list(self):
        with tempfile.TemporaryDirectory() as td:
            obj = Path(td) / "ids.json"
            obj.write_text(json.dumps({"sample_ids": ["q1", "q2"]}), encoding="utf-8")
            self.assertEqual(load_sample_ids(obj), ["q1", "q2"])
            arr = Path(td) / "arr.json"
            arr.write_text(json.dumps(["q3"]), encoding="utf-8")
            self.assertEqual(load_sample_ids(arr), ["q3"])

    def test_rejects_empty_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as td:
            empty = Path(td) / "empty.txt"
            empty.write_text("# nothing\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_sample_ids(empty)
            dup = Path(td) / "dup.txt"
            dup.write_text("q1\nq1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_sample_ids(dup)


if __name__ == "__main__":
    unittest.main()
