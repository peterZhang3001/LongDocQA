import tempfile
import unittest

from src.generator import GenerationResult
from src.methods.active import (aggregate_generations, build_ircot_thought_prompt,
                                run_ircot, run_iterretgen)
from src.methods.pipeline import RetrieverKit, build_context


def tiny_chunks():
    return [
        {"chunk_id": "c1", "page": 0, "text": "alpha revenue is ten",
         "start_word": 0, "end_word": 4},
        {"chunk_id": "c2", "page": 0, "text": "beta revenue is twenty",
         "start_word": 4, "end_word": 8},
        {"chunk_id": "c3", "page": 1, "text": "gamma cost is five",
         "start_word": 0, "end_word": 4},
    ]


def tiny_cfg():
    return {
        "generation": {"max_context_tokens": 1000, "max_new_tokens": 16},
        "retrieval": {
            "top_k": 2,
            "rrf_c": 60,
            "query_instruction": "",
            "reranker": {"model": "unused-in-dry-run", "top_n": 3},
            "iterretgen": {"first_stage": "hybrid", "rounds": 2},
        },
    }


class RecordingGenerator:
    backend = "test"

    def __init__(self):
        self.prompts = []

    def count_tokens(self, text):
        return len(text.split())

    def generate(self, prompt, max_new_tokens=128):
        self.prompts.append(prompt)
        text = "alpha [Pages: 1]" if len(self.prompts) == 1 \
            else "beta [Pages: 1]"
        return GenerationResult(text=text, input_tokens=10, output_tokens=2,
                                generation_time=0.01, backend="test")


class TestRerankDryRun(unittest.TestCase):
    def test_rerank_returns_topk_without_loading_a_model(self):
        with tempfile.TemporaryDirectory() as td:
            kit = RetrieverKit(tiny_cfg(), dry_run=True, cache_dir=td)
            sample = {"question": "alpha revenue", "doc_id": "doc"}
            bundle = build_context("rerank", sample, tiny_chunks(), kit,
                                   lambda s: len(s.split()), tiny_cfg())
        self.assertTrue(1 <= len(bundle.retrieved_chunk_ids) <= 2)
        self.assertEqual(bundle.router_decision, "rag")


class TestIterRetGen(unittest.TestCase):
    def test_uses_question_plus_intermediate_answer_for_next_retrieval(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = tiny_cfg()
            kit = RetrieverKit(cfg, dry_run=True, cache_dir=td)
            gen = RecordingGenerator()
            out = run_iterretgen(
                {"question": "What is alpha revenue?", "doc_id": "doc"},
                tiny_chunks(), kit, gen.count_tokens, cfg, gen)
        self.assertEqual(len(gen.prompts), 2)
        self.assertEqual(len(out["intermediate"]), 1)
        self.assertIn("What is alpha revenue? alpha",
                      out["intermediate"][0]["next_query"])
        self.assertEqual(out["bundle"].router_decision, "iterretgen")
        self.assertEqual(out["generation"].text, "beta [Pages: 1]")
        self.assertEqual(out["generation"].input_tokens, 20)
        self.assertIn("What is alpha revenue?", gen.prompts[1])

    def test_aggregate_sums_cost_and_keeps_last_text(self):
        a = GenerationResult(text="a", input_tokens=3, output_tokens=1,
                             generation_time=0.1, peak_memory_gb=1.0)
        b = GenerationResult(text="b", input_tokens=4, output_tokens=2,
                             generation_time=0.2, peak_memory_gb=2.0)
        merged = aggregate_generations([a, b])
        self.assertEqual(merged.text, "b")
        self.assertEqual(merged.input_tokens, 7)
        self.assertEqual(merged.output_tokens, 3)
        self.assertAlmostEqual(merged.generation_time, 0.3)
        self.assertEqual(merged.peak_memory_gb, 2.0)


class IRCoTRecordingGenerator:
    backend = "test"

    def __init__(self):
        self.prompts = []

    def count_tokens(self, text):
        return len(text.split())

    def generate(self, prompt, max_new_tokens=128):
        self.prompts.append(prompt)
        if len(self.prompts) <= 2:
            text = "I need to check the alpha revenue."
        else:
            text = "alpha [Pages: 1]"
        return GenerationResult(text=text, input_tokens=10, output_tokens=2,
                                generation_time=0.01, backend="test")


class TestIRCoT(unittest.TestCase):
    def test_two_thoughts_then_common_final_answer(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = tiny_cfg()
            cfg["retrieval"]["ircot"] = {"first_stage": "hybrid", "max_iter": 2,
                                          "thought_max_new_tokens": 16}
            kit = RetrieverKit(cfg, dry_run=True, cache_dir=td)
            gen = IRCoTRecordingGenerator()
            out = run_ircot(
                {"question": "What is alpha revenue?", "doc_id": "doc"},
                tiny_chunks(), kit, gen.count_tokens, cfg, gen)
        self.assertEqual(len(gen.prompts), 3)
        self.assertEqual(len(out["intermediate"]), 2)
        self.assertTrue(all(not x["is_final_thought"]
                            for x in out["intermediate"]))
        self.assertEqual(out["bundle"].router_decision, "ircot")
        self.assertEqual(out["generation"].text, "alpha [Pages: 1]")
        self.assertIn("Next thought:", gen.prompts[0])
        self.assertIn("What is alpha revenue?", gen.prompts[2])
        self.assertIn("[Page 1]", gen.prompts[2])

    def test_final_thought_stops_further_retrieval(self):
        class FinalGenerator(IRCoTRecordingGenerator):
            def generate(self, prompt, max_new_tokens=128):
                self.prompts.append(prompt)
                if len(self.prompts) == 1:
                    text = "So the answer is: alpha"
                else:
                    text = "alpha [Pages: 1]"
                return GenerationResult(text=text, input_tokens=10,
                                        output_tokens=2, generation_time=0.01,
                                        backend="test")

        with tempfile.TemporaryDirectory() as td:
            cfg = tiny_cfg()
            cfg["retrieval"]["ircot"] = {"first_stage": "hybrid", "max_iter": 2}
            kit = RetrieverKit(cfg, dry_run=True, cache_dir=td)
            gen = FinalGenerator()
            out = run_ircot(
                {"question": "What is alpha revenue?", "doc_id": "doc"},
                tiny_chunks(), kit, gen.count_tokens, cfg, gen)
        self.assertEqual(len(gen.prompts), 2)
        self.assertEqual(len(out["intermediate"]), 1)
        self.assertTrue(out["intermediate"][0]["is_final_thought"])

    def test_thought_prompt_contains_previous_thoughts(self):
        prompt = build_ircot_thought_prompt("Q?", "[Page 1]\nX", ["first thought"])
        self.assertIn("first thought", prompt)
        self.assertIn("Next thought:", prompt)


if __name__ == "__main__":
    unittest.main()
