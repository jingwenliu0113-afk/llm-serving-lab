#!/usr/bin/env python3
"""053 disclosure (descriptive_only): what the designer computed from Advanced's committed derived requests
(results/advanced/formal-20261011-adv/derived) before writing 053. Not E4 data, not a test.

Per run (B0 / K3 / T at 2K C 25, B0 at 8K C 8):
- short-class P95 client TTFT, and without the first C requests (the opening burst);
- the short tail (client TTFT >= that run's short P90): mean Q, P, F;
- the median short Q;
- the work-ahead fit (mixed, requests idx >= C): for each short request entering the queue at e (= arrival + F), the
  remaining prompt tokens of requests prefilling at e (linear progress over [s, s + P]) plus the prompt tokens of
  requests that entered before it and were not admitted yet, divided by a prefill rate (median over the run's long
  requests of 32,640 / P); corr(Q, prediction), the no-intercept slope Q ~ k x prediction, the tail means, and the
  long share of that work.
Run from the repo root: python3 results/stage_e/prereg-e4/workahead.py
"""
import json
import statistics as st
from pathlib import Path

D = Path("results/advanced/formal-20261011-adv/derived")


def pct(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def load(cond, L, mix, r):
    rows = [json.loads(x) for x in (D / f"{cond}-{L}-{mix}-r{r}-requests.jsonl").read_text().splitlines()]
    for x in rows:
        x["e"] = x["arrival"] + x["F_ms"] / 1000
        x["s"] = x["e"] + x["Q_ms"] / 1000
        x["f"] = x["s"] + x["P_ms"] / 1000
    return rows


def decomposition(cond, L, mix, r, C):
    rows = load(cond, L, mix, r)
    sh = [x for x in rows if x["cls"] == "short"]
    p90 = pct([x["client_ttft_ms"] for x in sh], 90)
    tail = [x for x in sh if x["client_ttft_ms"] >= p90]
    dur = max(x["f"] for x in rows) - min(x["arrival"] for x in rows)
    return {"p95": pct([x["client_ttft_ms"] for x in sh], 95),
            "p95_excl_first_C": pct([x["client_ttft_ms"] for x in sh if x["idx"] >= C], 95),
            "tail_Q": st.mean(x["Q_ms"] for x in tail), "tail_P": st.mean(x["P_ms"] for x in tail),
            "tail_F": st.mean(x["F_ms"] for x in tail), "median_Q": st.median(x["Q_ms"] for x in sh),
            "req_per_s": len(rows) / dur, "prompt_tok_per_s": sum(x["prompt_tokens"] for x in rows) / dur,
            "long_token_share": sum(x["prompt_tokens"] for x in rows if x["cls"] == "long")
            / sum(x["prompt_tokens"] for x in rows)}


def workahead(cond, L, r, C):
    rows = load(cond, L, "mixed", r)
    lo = [x for x in rows if x["cls"] == "long"]
    rate = st.median(x["prompt_tokens"] / (x["P_ms"] / 1000) for x in lo)
    pts = []
    for s in (x for x in rows if x["cls"] == "short" and x["idx"] >= C):
        t = s["e"]
        run = [(y, y["prompt_tokens"] * (y["f"] - t) / (y["f"] - y["s"])) for y in rows
               if y is not s and y["s"] <= t < y["f"]]
        ahead = [(y, y["prompt_tokens"]) for y in rows if y is not s and y["e"] < t and y["s"] > t]
        work = sum(w for _, w in run + ahead)
        pts.append((s["Q_ms"], work / rate * 1000, sum(w for y, w in run + ahead if y["cls"] == "long") / work
                    if work else 0.0))
    q, pr = [p[0] for p in pts], [p[1] for p in pts]
    mq, mp = st.mean(q), st.mean(pr)
    corr = sum((a - mq) * (b - mp) for a, b in zip(q, pr)) / (
        sum((a - mq) ** 2 for a in q) * sum((b - mp) ** 2 for b in pr)) ** 0.5
    tail = sorted(pts)[int(0.9 * len(pts)):]
    return {"rate_tok_s": rate, "n": len(pts), "corr": corr,
            "slope": sum(a * b for a, b in zip(q, pr)) / sum(b * b for b in pr),
            "tail_Q": st.mean(p[0] for p in tail), "tail_pred": st.mean(p[1] for p in tail),
            "tail_long_share": st.mean(p[2] for p in tail), "all_long_share": st.mean(p[2] for p in pts)}


def fmt(d):
    return " ".join(f"{k}={v:.3f}" if isinstance(v, float) and abs(v) < 10 else f"{k}={v:.0f}"
                    if isinstance(v, float) else f"{k}={v}" for k, v in d.items())


for cond, L, C in (("B0", 2048, 25), ("K3", 2048, 25), ("T", 2048, 25), ("B0", 8192, 8)):
    for mix in ("uniform", "mixed"):
        for r in (1, 2, 3):
            print(f"decomp {cond} L{L} C{C} {mix} r{r}: {fmt(decomposition(cond, L, mix, r, C))}")
    for r in (1, 2, 3):
        print(f"workahead {cond} L{L} C{C} mixed r{r}: {fmt(workahead(cond, L, r, C))}")
