import unittest

from oai_ttft_bench import (
    build_long_context_prompt,
    compute_metrics,
    format_markdown,
    parse_sse_line,
)


class TestOaiTtftBench(unittest.TestCase):
    def test_parse_sse_line(self) -> None:
        self.assertIsNone(parse_sse_line(""))
        self.assertIsNone(parse_sse_line(": keepalive"))
        self.assertIsNone(parse_sse_line("data: [DONE]"))
        obj = parse_sse_line('data: {"choices":[{"delta":{"content":"hi"}}]}')
        self.assertEqual(obj["choices"][0]["delta"]["content"], "hi")

    def test_compute_metrics(self) -> None:
        r = compute_metrics("t1", prompt_tokens=100, completion_tokens=200, ttft_s=0.5, wall_s=10.5)
        self.assertEqual(r.decode_s, 10.0)
        self.assertEqual(r.decode_tok_s, 20.0)
        self.assertIsNone(r.needle_ok)

    def test_long_context_prompt_contains_needle(self) -> None:
        prompt = build_long_context_prompt(200, "CODE-999")
        self.assertIn("CODE-999", prompt)
        self.assertGreater(len(prompt.split()), 150)

    def test_format_markdown(self) -> None:
        r = compute_metrics("needle", 4096, 64, 2.0, 5.2, needle_ok=True)
        md = format_markdown([r])
        self.assertIn("| needle | 4096 | 64 | 2.00 | 3.20 | 20.00 | PASS |", md)


if __name__ == "__main__":
    unittest.main()
