import unittest

from src.chunking import chunk_document, chunk_pages, clean_text
from src.retrievers.bm25 import BM25, tokenize
from src.retrievers.hybrid import rrf_fuse


class TestClean(unittest.TestCase):
    def test_dehyphenation(self):
        self.assertEqual(clean_text("infor-\nmation"), "information")

    def test_whitespace(self):
        self.assertEqual(clean_text("  a\t\tb  "), "a b")


class TestChunking(unittest.TestCase):
    def test_no_cross_page(self):
        pages = [(0, " ".join(f"a{i}" for i in range(400))),
                 (1, " ".join(f"b{i}" for i in range(400)))]
        chunks = chunk_pages("doc", pages, chunk_words=100, overlap_words=10)
        for c in chunks:
            if c.page == 0:
                self.assertTrue(all(t.startswith("a") for t in c.text.split()))
            else:
                self.assertTrue(all(t.startswith("b") for t in c.text.split()))

    def test_page_index_preserved(self):
        chunks = chunk_pages("d", [(3, "word " * 300), (7, "word " * 300)],
                             chunk_words=100, overlap_words=20)
        self.assertEqual({c.page for c in chunks}, {3, 7})

    def test_short_page_kept(self):
        chunks = chunk_pages("d", [(2, "tiny page")], chunk_words=100)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].page, 2)

    def test_empty_page_skipped(self):
        chunks = chunk_pages("d", [(0, "   "), (1, "x " * 50)], chunk_words=10, overlap_words=2)
        self.assertTrue(all(c.page == 1 for c in chunks))

    def test_invalid_overlap_rejected(self):
        with self.assertRaises(ValueError):
            chunk_pages("d", [(0, "x " * 50)], chunk_words=10, overlap_words=10)

    def test_document_mode(self):
        chunks = chunk_document("mfqa", "word " * 2000, chunk_words=100, overlap_words=10)
        self.assertGreater(len(chunks), 1)


class TestBM25(unittest.TestCase):
    def setUp(self):
        corpus = [
            "the cat sat on the mat".split(),
            "the dog chased the cat".split(),
            "quantum chromodynamics is hard".split(),
        ]
        self.bm25 = BM25(corpus)

    def test_tokenize_drops_stopwords(self):
        self.assertEqual(tokenize("The cat and the dog"), ["cat", "dog"])

    def test_ranks_relevant_first(self):
        hits = self.bm25.search("cat", top_k=3)
        self.assertTrue(hits)
        self.assertIn(hits[0][0], (0, 1))

    def test_no_match_returns_empty(self):
        self.assertEqual(self.bm25.search("zebra", top_k=3), [])

    def test_scores_descending(self):
        hits = self.bm25.search("cat dog", top_k=3)
        scores = [s for _, s in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))


class TestRRF(unittest.TestCase):
    def test_fusion(self):
        fused = rrf_fuse({"bm25": ["a", "b", "c"], "dense": ["c", "a"]}, c=60)
        ids = [d for d, _ in fused]
        self.assertEqual(set(ids), {"a", "b", "c"})
        self.assertEqual(ids[0], "a")  # a is rank1 and rank2 -> highest

    def test_missing_doc_contributes_zero(self):
        fused = rrf_fuse({"bm25": ["a"], "dense": ["b"]}, c=0)
        self.assertEqual(len(fused), 2)
        self.assertAlmostEqual(dict(fused)["a"], 1.0)

    def test_empty(self):
        self.assertEqual(rrf_fuse({}), [])


if __name__ == "__main__":
    unittest.main()
