import unittest

from src.metrics import (
    aggregate,
    all_evidence_hit,
    anls,
    answer_f1,
    answer_score,
    citation_prf,
    exact_match,
    levenshtein,
    normalize_answer,
    numeric_match,
    page_recall,
    refusal_scores,
    token_f1,
)


class TestNormalisation(unittest.TestCase):
    def test_lowercase_punct_articles(self):
        self.assertEqual(normalize_answer("The Cat, sat on a mat!"), "cat sat on mat")

    def test_empty(self):
        self.assertEqual(normalize_answer(None), "")


class TestTokenF1(unittest.TestCase):
    def test_perfect(self):
        self.assertAlmostEqual(token_f1("paris", "Paris."), 1.0)

    def test_partial(self):
        # pred has 2 tokens, gold has 3, 2 overlap -> p=1, r=2/3
        self.assertAlmostEqual(token_f1("new york city", "new york"), 0.8, places=6)

    def test_disjoint(self):
        self.assertEqual(token_f1("yes", "no"), 0.0)

    def test_empty_both(self):
        self.assertEqual(token_f1("", ""), 1.0)

    def test_max_over_references(self):
        self.assertAlmostEqual(answer_f1("42", ["41", "42"]), 1.0)


class TestExactMatch(unittest.TestCase):
    def test_match(self):
        self.assertEqual(exact_match("The Answer", ["answer"]), 1.0)

    def test_no_match(self):
        self.assertEqual(exact_match("answer", ["answers"]), 0.0)


class TestANLS(unittest.TestCase):
    def test_levenshtein(self):
        self.assertEqual(levenshtein("kitten", "sitting"), 3)
        self.assertEqual(levenshtein("", "abc"), 3)

    def test_identical(self):
        self.assertAlmostEqual(anls("Q3 2022", "q3 2022"), 1.0)

    def test_below_threshold_zeroes(self):
        # very different strings must fall below tau=0.5 and be mapped to 0
        self.assertEqual(anls("completely different", "abcd"), 0.0)

    def test_mild_typo_kept(self):
        score = anls("revenue", "revenues", threshold=0.5)
        self.assertGreater(score, 0.5)
        self.assertLess(score, 1.0)


class TestNumeric(unittest.TestCase):
    def test_exact_int(self):
        self.assertEqual(numeric_match("42", "42"), 1.0)

    def test_float_tolerance(self):
        self.assertEqual(numeric_match("3.14", "3.1400001"), 1.0)

    def test_wrong(self):
        self.assertEqual(numeric_match("42", "43"), 0.0)

    def test_format_dispatch(self):
        self.assertEqual(answer_score("42", ["42"], "Int"), 1.0)
        self.assertEqual(answer_score("42", ["42"], None), 1.0)


class TestEvidence(unittest.TestCase):
    def test_page_recall(self):
        self.assertAlmostEqual(page_recall([1, 2, 3], [2, 3]), 1.0)
        self.assertAlmostEqual(page_recall([1], [1, 2]), 0.5)

    def test_empty_gold_is_nan(self):
        self.assertNotEqual(page_recall([1], []), page_recall([1], []))

    def test_all_hit(self):
        self.assertEqual(all_evidence_hit([1, 2], [1, 2]), 1.0)
        self.assertEqual(all_evidence_hit([1], [1, 2]), 0.0)

    def test_citation_prf(self):
        p, r, f = citation_prf([1, 2, 9], [2, 3])
        self.assertAlmostEqual(p, 1 / 3)
        self.assertAlmostEqual(r, 1 / 2)


class TestRefusal(unittest.TestCase):
    def test_confusion(self):
        rows = [
            {"is_answerable": False, "refused": True},   # tp
            {"is_answerable": False, "refused": False},  # fn
            {"is_answerable": True, "refused": True},    # fp
            {"is_answerable": True, "refused": False},   # tn
            {"is_answerable": None, "refused": True},    # skipped
        ]
        s = refusal_scores(rows)
        self.assertEqual((s["refusal_tp"], s["refusal_fn"], s["refusal_fp"], s["refusal_tn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(s["refusal_precision"], 0.5)
        self.assertAlmostEqual(s["refusal_recall"], 0.5)


class TestAggregate(unittest.TestCase):
    def test_drops_nan(self):
        out = aggregate([{"f1": 1.0}, {"f1": float("nan")}, {"f1": 0.0}], ["f1"])
        self.assertAlmostEqual(out["f1"], 0.5)
        self.assertEqual(out["n"], 3)


if __name__ == "__main__":
    unittest.main()
