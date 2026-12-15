import unittest

from src.methods.pipeline import fit_direct, fit_ranked, reconstruct_pages
from src.prompts import REFUSAL, build_prompt, format_context, parse_output


class TestPrompt(unittest.TestCase):
    def test_contains_question_and_context(self):
        p = build_prompt("Who won?", "[Page 1]\nAlice won.")
        self.assertIn("Who won?", p)
        self.assertIn("[Page 1]", p)
        self.assertIn(REFUSAL, p)

    def test_one_based_pages(self):
        self.assertIn("[Page 3]", format_context([(2, "x")]))


class TestParseOutput(unittest.TestCase):
    def test_answer_and_pages(self):
        r = parse_output("18.29% [Pages: 3, 5]")
        self.assertEqual(r["answer"], "18.29%")
        self.assertEqual(r["cited_pages_1based"], [3, 5])
        self.assertFalse(r["refused"])

    def test_refusal(self):
        r = parse_output("Not answerable [Pages: 1]")
        self.assertTrue(r["refused"])
        self.assertEqual(r["answer"], REFUSAL)

    def test_refusal_without_pages(self):
        self.assertTrue(parse_output("Not answerable")["refused"])

    def test_refusal_with_empty_pages(self):
        r = parse_output("Not answerable [Pages: ]")
        self.assertTrue(r["refused"])
        self.assertEqual(r["answer"], REFUSAL)

    def test_answer_prefix_stripped(self):
        r = parse_output("Answer: Berlin [Pages: 2]")
        self.assertEqual(r["answer"], "Berlin")

    def test_page_range(self):
        r = parse_output("yes [Pages: 3-5]")
        self.assertEqual(r["cited_pages_1based"], [3, 4, 5])

    def test_bare_page_mention(self):
        r = parse_output("Berlin. Pages: 7")
        self.assertEqual(r["cited_pages_1based"], [7])


class TestReconstruct(unittest.TestCase):
    def test_overlap_collapses(self):
        chunks = [
            {"chunk_id": "a", "page": 0, "text": "one two three four", "start_word": 0, "end_word": 4},
            {"chunk_id": "b", "page": 0, "text": "three four five six", "start_word": 2, "end_word": 6},
        ]
        pages = reconstruct_pages(chunks)
        self.assertEqual(pages, [(0, "one two three four five six")])

    def test_pages_sorted(self):
        chunks = [
            {"chunk_id": "b", "page": 2, "text": "second", "start_word": 0, "end_word": 1},
            {"chunk_id": "a", "page": 1, "text": "first", "start_word": 0, "end_word": 1},
        ]
        self.assertEqual([p for p, _ in reconstruct_pages(chunks)], [1, 2])


class TestBudget(unittest.TestCase):
    def test_direct_truncates(self):
        pages = [(i, "word " * 100) for i in range(10)]
        count = lambda s: len(s.split())  # noqa: E731
        b = fit_direct(pages, count, budget=250)
        self.assertTrue(b.truncated)
        self.assertGreater(b.truncation_ratio, 0)
        self.assertLessEqual(count(b.context), 250)

    def test_direct_no_truncation(self):
        pages = [(0, "short text")]
        b = fit_direct(pages, lambda s: len(s.split()), budget=1000)
        self.assertFalse(b.truncated)

    def test_ranked_stops_at_budget(self):
        ranked = [({"chunk_id": f"c{i}", "page": i, "text": "word " * 50,
                    "start_word": 0, "end_word": 50}, 1.0 - i * 0.1) for i in range(5)]
        b = fit_ranked(ranked, lambda s: len(s.split()), budget=120, max_k=5)
        self.assertLessEqual(len(b.retrieved_chunk_ids), 3)
        self.assertGreaterEqual(len(b.retrieved_chunk_ids), 1)

    def test_ranked_restores_doc_order(self):
        ranked = [
            ({"chunk_id": "late", "page": 9, "text": "nine", "start_word": 0, "end_word": 1}, 0.9),
            ({"chunk_id": "early", "page": 2, "text": "two", "start_word": 0, "end_word": 1}, 0.8),
        ]
        b = fit_ranked(ranked, lambda s: 100, budget=10000, max_k=2)
        self.assertEqual([p for p, _ in b.blocks], [2, 9])


if __name__ == "__main__":
    unittest.main()
