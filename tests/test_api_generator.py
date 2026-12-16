import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.generator import APIGenerator, APIError, StubGenerator, build_generator
from src.utils import load_config, load_dotenv


ROOT = Path(__file__).resolve().parent.parent


def ok_response(content="Paris", model="test-model", prompt_tokens=10,
                completion_tokens=2, finish_reason="stop"):
    body = {
        "id": "resp-1",
        "model": model,
        "choices": [{"message": {"content": content},
                     "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": prompt_tokens,
                  "completion_tokens": completion_tokens},
    }
    return 200, {"x-request-id": "hdr-1"}, json.dumps(body)


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, payload, headers, timeout):
        self.calls.append((url, payload, headers, timeout))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class TestAPIGenerator(unittest.TestCase):
    def make(self, responses, **kwargs):
        transport = FakeTransport(responses)
        kwargs.setdefault("api_key_env", "TEST_API_KEY")
        kwargs.setdefault("sleep_fn", lambda _seconds: None)
        gen = APIGenerator(
            "test-model", "https://example.com/v1",
            transport=transport, **kwargs)
        return gen, transport

    def test_generate_parses_response_and_builds_payload(self):
        gen, transport = self.make([ok_response()])
        with patch.dict(os.environ, {"TEST_API_KEY": "sk-unit-test"}):
            gen.load()
        res = gen.generate("hello prompt", max_new_tokens=32)

        self.assertEqual(res.text, "Paris")
        self.assertEqual(res.input_tokens, 10)
        self.assertEqual(res.output_tokens, 2)
        self.assertEqual(res.finish_reason, "stop")
        self.assertEqual(res.returned_model, "test-model")
        self.assertEqual(res.request_id, "resp-1")
        self.assertEqual(res.attempts, 1)
        self.assertEqual(res.backend, "api")
        self.assertEqual(gen.endpoint, "https://example.com/v1/chat/completions")

        url, payload, headers, timeout = transport.calls[0]
        self.assertEqual(url, "https://example.com/v1/chat/completions")
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(payload["messages"], [{"role": "user", "content": "hello prompt"}])
        self.assertEqual(payload["temperature"], 0.0)
        self.assertEqual(payload["max_tokens"], 32)
        self.assertFalse(payload["stream"])
        self.assertEqual(headers["Authorization"], "Bearer sk-unit-test")
        self.assertEqual(timeout, 300.0)

    def test_retries_429_and_honors_retry_after(self):
        sleeps = []
        gen, transport = self.make(
            [(429, {"Retry-After": "0"}, "rate limited"), ok_response()],
            sleep_fn=sleeps.append)
        with patch.dict(os.environ, {"TEST_API_KEY": "sk-unit-test"}):
            gen.load()
        res = gen.generate("hello")
        self.assertEqual(res.attempts, 2)
        self.assertEqual(len(transport.calls), 2)
        self.assertEqual(sleeps, [2.0])

    def test_retries_network_error_then_succeeds(self):
        gen, transport = self.make([TimeoutError("timed out"), ok_response()])
        with patch.dict(os.environ, {"TEST_API_KEY": "sk-unit-test"}):
            gen.load()
        res = gen.generate("hello")
        self.assertEqual(res.attempts, 2)
        self.assertEqual(len(transport.calls), 2)

    def test_auth_error_is_not_retried_and_does_not_leak_key(self):
        gen, transport = self.make(
            [(401, {}, "invalid api key"), ok_response()])
        with patch.dict(os.environ, {"TEST_API_KEY": "sk-secret-value"}):
            gen.load()
        with self.assertRaises(APIError) as ctx:
            gen.generate("hello")
        self.assertEqual(ctx.exception.status, 401)
        self.assertFalse(ctx.exception.retryable)
        self.assertEqual(len(transport.calls), 1)
        self.assertNotIn("sk-secret-value", str(ctx.exception))

    def test_missing_key_is_a_load_error(self):
        gen, _transport = self.make([ok_response()])
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                gen.load()
        self.assertIn("TEST_API_KEY", str(ctx.exception))

    def test_empty_key_env_means_no_auth_header(self):
        gen, transport = self.make([ok_response()], api_key_env="")
        gen.load()
        gen.generate("hello")
        self.assertNotIn("Authorization", transport.calls[0][2])

    def test_usage_falls_back_to_token_counter(self):
        body = {
            "id": "r2",
            "model": "test-model",
            "choices": [{"message": {"content": "two words"},
                         "finish_reason": "stop"}],
        }
        gen, _transport = self.make([(200, {}, json.dumps(body))])
        with patch.dict(os.environ, {"TEST_API_KEY": "sk-unit-test"}):
            gen.load()
        prompt = "one two three"
        res = gen.generate(prompt)
        self.assertEqual(res.input_tokens, gen.count_tokens(prompt))
        self.assertEqual(res.output_tokens, gen.count_tokens("two words"))

    def test_bad_json_and_missing_choices_raise_api_error(self):
        gen, _transport = self.make([(200, {}, "not-json")])
        with patch.dict(os.environ, {"TEST_API_KEY": "sk-unit-test"}):
            gen.load()
        with self.assertRaises(APIError):
            gen.generate("hello")

        gen2, _transport2 = self.make([(200, {}, json.dumps({"id": "x"}))])
        with patch.dict(os.environ, {"TEST_API_KEY": "sk-unit-test"}):
            gen2.load()
        with self.assertRaises(APIError):
            gen2.generate("hello")

    def test_describe_never_contains_key(self):
        gen, _transport = self.make([ok_response()])
        with patch.dict(os.environ, {"TEST_API_KEY": "sk-secret-value"}):
            gen.load()
        described = json.dumps(gen.describe())
        self.assertNotIn("sk-secret-value", described)
        self.assertEqual(gen.describe()["endpoint"],
                         "https://example.com/v1/chat/completions")


class TestBuildGeneratorAPI(unittest.TestCase):
    def test_api_requires_tokenizer(self):
        cfg = {"generation": {
            "backend": "api", "model": "m",
            "api_base_url": "https://example.com/v1", "api_key_env": "",
        }}
        with self.assertRaises(ValueError):
            build_generator(cfg)

    def test_unknown_backend_is_rejected(self):
        cfg = {"generation": {"backend": "nope", "model": "m"}}
        with self.assertRaises(ValueError):
            build_generator(cfg)

    def test_dry_run_always_returns_stub(self):
        cfg = {"generation": {
            "backend": "api", "model": "m",
            "api_base_url": "https://example.com/v1", "api_key_env": "",
            "tokenizer": "some-tokenizer",
        }}
        self.assertIsInstance(build_generator(cfg, dry_run=True), StubGenerator)

    def test_api_config_is_mapped(self):
        cfg = {"generation": {
            "backend": "api", "model": "m",
            "api_base_url": "https://example.com/v1", "api_key_env": "",
            "tokenizer": "Qwen/Qwen3-4B-Instruct-2507",
            "api_extra_body": {"enable_thinking": False},
            "temperature": 0.0, "top_p": None,
        }}
        with patch.object(APIGenerator, "_load_tokenizer") as loader:
            gen = build_generator(cfg)
        loader.assert_called_once_with("Qwen/Qwen3-4B-Instruct-2507")
        self.assertIsInstance(gen, APIGenerator)
        self.assertEqual(gen.endpoint, "https://example.com/v1/chat/completions")
        self.assertEqual(gen.extra_body, {"enable_thinking": False})


class TestConfigExtends(unittest.TestCase):
    def test_child_overrides_nested_values(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "base.yaml").write_text(
                "retrieval:\n  top_k: 5\ngeneration:\n  model: base\n"
                "  max_context_tokens: 32768\n", encoding="utf-8")
            (root / "child.yaml").write_text(
                "extends: base.yaml\ngeneration:\n  backend: api\n"
                "  max_context_tokens: 8192\n", encoding="utf-8")
            cfg = load_config(root / "child.yaml")
        self.assertEqual(cfg["generation"]["model"], "base")
        self.assertEqual(cfg["generation"]["backend"], "api")
        self.assertEqual(cfg["generation"]["max_context_tokens"], 8192)
        self.assertEqual(cfg["retrieval"]["top_k"], 5)

    def test_circular_extends_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "a.yaml").write_text("extends: b.yaml\n", encoding="utf-8")
            (root / "b.yaml").write_text("extends: a.yaml\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(root / "a.yaml")

    def test_project_api_configs_inherit_defaults(self):
        for name in ("api_qwen30b.yaml", "api_deepseek.yaml"):
            cfg = load_config(ROOT / "configs" / name)
            self.assertEqual(cfg["generation"]["backend"], "api")
            self.assertEqual(cfg["generation"]["max_context_tokens"], 32768)
            self.assertEqual(cfg["generation"]["model"],
                             "qwen3-30b-a3b-instruct-2507" if "qwen" in name
                             else "deepseek-chat")
            self.assertEqual(cfg["retrieval"]["top_k"], 5)
            self.assertTrue(cfg["generation"]["tokenizer"])


class TestDotenv(unittest.TestCase):
    def test_loads_simple_lines_without_overriding_existing_env(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / ".env"
            p.write_text(
                '# comment\n'
                'DEEPSEEK_API_KEY="sk-from-file"\n'
                'export DASHSCOPE_API_KEY=sk-second\n'
                "EMPTY_VALUE=\n",
                encoding="utf-8")
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "already-set"}, clear=True):
                names = load_dotenv(p)
                self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "already-set")
                self.assertEqual(os.environ["DASHSCOPE_API_KEY"], "sk-second")
                self.assertEqual(os.environ["EMPTY_VALUE"], "")
                self.assertNotIn("DEEPSEEK_API_KEY", names)
                self.assertIn("DASHSCOPE_API_KEY", names)
                self.assertIn("EMPTY_VALUE", names)

    def test_missing_file_is_a_noop(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(load_dotenv(Path(td) / "missing.env"), [])


if __name__ == "__main__":
    unittest.main()
