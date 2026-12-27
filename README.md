# oai-ttft-bench

Zero-dependency Python CLI for benchmarking OpenAI-compatible `/v1/chat/completions` servers (such as `llama.cpp`, `vLLM`, `SGLang`, or `Seppia`).

## Features

- Measures **streaming TTFT**, **pure decode speed (`tok/s`)**, and **end-to-end wall time**
- Tests **multi-turn prefix/KV cache reuse** automatically
- Optional **long-context needle-in-a-haystack** prefill + reuse check (`--long-words`)
- Prints a clean Markdown table and optional JSON report (`--json-out`)
- Uses only the Python standard library (Python 3.9+)

## Quick Start

```bash
python oai_ttft_bench.py \
  --url http://127.0.0.1:8080 \
  --model my-local-model \
  --max-tokens 256 \
  --long-words 4000 \
  --json-out report.json
```

## Run Tests

```bash
python -m unittest discover -v
```

## License

MIT
