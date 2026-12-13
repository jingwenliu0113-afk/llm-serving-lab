#!/usr/bin/env python3
"""Stage E4 client (decision 053 §3): Core B's `vllm bench serve`, unchanged, plus a per-request priority for the long
requests. vLLM 0.30.0's bench merges each SampleRequest's request_overrides into that request's body, and its
completions API passes `priority` to the engine (lower is served first; an engine without --scheduling-policy priority
rejects any value other than 0). This wrapper sets request_overrides = {"priority": P} on every sampled request whose
prompt has >= min_tokens tokens, writes which ones to --record before the first request, and then runs vLLM's own CLI
with the remaining arguments. Nothing else changes: no request is added, dropped, reordered or edited.

Usage (WSL, the research venv):
    .venv/bin/python benchmarks/bench_priority.py --long-min-tokens 2049 --long-priority 1 --record <file.json> \\
        -- bench serve <Core B's bench arguments>
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path


def assign(requests: list, *, min_tokens: int, priority: int) -> tuple:
    """(requests, record): each request with prompt_len >= min_tokens gets request_overrides["priority"] = priority
    (other overrides kept); the record lists the positions, prompt lengths and the value."""
    out, long_idx, long_lens = [], [], []
    for i, r in enumerate(requests):
        if r.prompt_len >= min_tokens:
            r = dataclasses.replace(r, request_overrides={**(r.request_overrides or {}), "priority": priority})
            long_idx.append(i)
            long_lens.append(r.prompt_len)
        out.append(r)
    record = {"n": len(requests), "min_tokens": min_tokens, "priority": priority, "long_indices": long_idx,
              "long_prompt_lens": long_lens,
              "short_with_priority": sum(1 for r in out if r.prompt_len < min_tokens
                                         and (r.request_overrides or {}).get("priority") not in (None, 0))}
    return out, record


def parse(argv: list) -> tuple:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--long-min-tokens", type=int, required=True)
    parser.add_argument("--long-priority", type=int, required=True)
    parser.add_argument("--record", required=True)
    if "--" not in argv:
        parser.error("the vLLM arguments follow a literal --")
    i = argv.index("--")
    args = parser.parse_args(argv[:i])
    rest = argv[i + 1:]
    if rest[:2] != ["bench", "serve"]:
        parser.error("the vLLM arguments must start with: bench serve")
    return args, rest


def main(argv: list | None = None) -> int:  # pragma: no cover - imports vLLM, WSL only
    args, rest = parse(sys.argv[1:] if argv is None else argv)
    import vllm.benchmarks.serve as serve
    original = serve.get_samples

    def get_samples(bench_args, tokenizer):
        requests, record = assign(original(bench_args, tokenizer), min_tokens=args.long_min_tokens,
                                  priority=args.long_priority)
        Path(args.record).write_text(json.dumps(record) + "\n")
        return requests

    serve.get_samples = get_samples
    from vllm.entrypoints.cli.main import main as vllm_main
    sys.argv = ["vllm", *rest]
    vllm_main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
