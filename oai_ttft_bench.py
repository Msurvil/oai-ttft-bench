#!/usr/bin/env python3
"""Zero-dependency CLI benchmark for OpenAI-compatible chat completion servers.

Measures streaming TTFT, decode throughput (tok/s), multi-turn prefix-cache
reuse speedup, and optional long-context needle retrieval accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple


@dataclass
class TurnResult:
    name: str
    prompt_tokens: int
    completion_tokens: int
    ttft_s: float
    decode_s: float
    wall_s: float
    decode_tok_s: float
    needle_ok: Optional[bool] = None


def parse_sse_line(raw_line: str) -> Optional[Dict[str, Any]]:
    line = raw_line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    return json.loads(payload)


def compute_metrics(
    name: str,
    prompt_tokens: int,
    completion_tokens: int,
    ttft_s: float,
    wall_s: float,
    needle_ok: Optional[bool] = None,
) -> TurnResult:
    decode_s = max(wall_s - ttft_s, 1e-6)
    tok_s = completion_tokens / decode_s if completion_tokens > 0 else 0.0
    return TurnResult(
        name=name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        ttft_s=round(ttft_s, 3),
        decode_s=round(decode_s, 3),
        wall_s=round(wall_s, 3),
        decode_tok_s=round(tok_s, 2),
        needle_ok=needle_ok,
    )


def stream_chat(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
    api_key: Optional[str],
    timeout_s: int,
) -> Tuple[str, int, int, float, float]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    chunks: List[str] = []
    chunk_count = 0
    prompt_tokens = 0
    completion_tokens = 0

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            event = parse_sse_line(raw.decode("utf-8", errors="replace"))
            if not event:
                continue
            usage = event.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
            choices = event.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks.append(piece)
                    chunk_count += 1

    t1 = time.perf_counter()
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t1 - t0)
    if completion_tokens == 0:
        completion_tokens = chunk_count
    return "".join(chunks), prompt_tokens, completion_tokens, ttft_s, t1 - t0


def build_long_context_prompt(target_words: int, needle: str) -> str:
    filler = (
        "Distributed storage engines balance write amplification, cache locality, "
        "and tail latency across NVMe tiers while preserving crash consistency. "
    )
    words_per_block = len(filler.split())
    half = max(1, (target_words // 2) // words_per_block)
    return (
        (filler * half)
        + f"\nIMPORTANT REFERENCE CODE: {needle}\n"
        + (filler * half)
        + "\nWhat is the exact IMPORTANT REFERENCE CODE mentioned above? Reply concisely."
    )


def format_markdown(results: Iterable[TurnResult]) -> str:
    lines = [
        "| Turn | Prompt | Gen | TTFT (s) | Decode (s) | Decode (tok/s) | Needle |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in results:
        needle = "-" if r.needle_ok is None else ("PASS" if r.needle_ok else "FAIL")
        lines.append(
            f"| {r.name} | {r.prompt_tokens} | {r.completion_tokens} | "
            f"{r.ttft_s:.2f} | {r.decode_s:.2f} | {r.decode_tok_s:.2f} | {needle} |"
        )
    return "\n".join(lines)


def run_suite(args: argparse.Namespace) -> List[TurnResult]:
    results: List[TurnResult] = []

    m1 = [{"role": "user", "content": "Write a minimal Python LRU cache class with get and put."}]
    ans1, p1, c1, ttft1, wall1 = stream_chat(
        args.url, args.model, m1, args.max_tokens, args.temperature, args.api_key, args.timeout
    )
    results.append(compute_metrics("short_code", p1, c1, ttft1, wall1))

    m2 = m1 + [
        {"role": "assistant", "content": ans1},
        {"role": "user", "content": "Add TTL expiration support using an explicit now_ms parameter."},
    ]
    _, p2, c2, ttft2, wall2 = stream_chat(
        args.url, args.model, m2, args.max_tokens, args.temperature, args.api_key, args.timeout
    )
    results.append(compute_metrics("multiturn_reuse", p2, c2, ttft2, wall2))

    if args.long_words > 0:
        needle = "ORBIT-7429-DELTA"
        m3 = [{"role": "user", "content": build_long_context_prompt(args.long_words, needle)}]
        ans3, p3, c3, ttft3, wall3 = stream_chat(
            args.url, args.model, m3, min(args.max_tokens, 128), 0.0, args.api_key, args.timeout
        )
        results.append(
            compute_metrics("long_cold_needle", p3, c3, ttft3, wall3, needle_ok=(needle in ans3))
        )

        m4 = m3 + [
            {"role": "assistant", "content": ans3},
            {"role": "user", "content": "Summarize the main topic of the passage in two sentences."},
        ]
        _, p4, c4, ttft4, wall4 = stream_chat(
            args.url, args.model, m4, min(args.max_tokens, 128), 0.0, args.api_key, args.timeout
        )
        results.append(compute_metrics("long_reuse", p4, c4, ttft4, wall4))

    return results


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark OpenAI-compatible chat completion endpoints.")
    p.add_argument("--url", default="http://127.0.0.1:8080", help="Server base URL")
    p.add_argument("--model", required=True, help="Model ID to query")
    p.add_argument("--api-key", default=None, help="Optional Bearer token")
    p.add_argument("--max-tokens", type=int, default=256, help="Max tokens per turn")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    p.add_argument("--long-words", type=int, default=0, help="Optional long-context word count (0 disables)")
    p.add_argument("--timeout", type=int, default=180, help="HTTP read timeout in seconds")
    p.add_argument("--json-out", default=None, help="Optional JSON output file path")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        results = run_suite(args)
    except urllib.error.URLError as exc:
        print(f"Request failed: {exc}", file=sys.stderr)
        return 1

    print(format_markdown(results))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump([asdict(r) for r in results], fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
