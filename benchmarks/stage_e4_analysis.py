#!/usr/bin/env python3
"""Stage E4 analysis (decision 053 §4-6) of one formal session: 024's quantities with the frozen functions of
adv_analysis and stage_e2_analysis (cell, gate, versus, describe), every contrast inside the session.

- Per cell (B0@25, T@25, P@25, PT@25): U, M (short-class P95 TTFT, uniform / mixed, mean of 3 valid restarts; NT
  otherwise), rho = ln(M / U); against B0@25: f = 1 - rho_c / rho_0, the 024 A5 category, m = ln(M_0 / M_c),
  u = ln(U_c / U_0); E = category M / P and m >= m_effective, else I (041 v3 §2.2).
- H-C0 gate on B0@25: core_b_analysis.h_b4_values (>= 20 % and beyond noise).
- Hypotheses: H-E4-0 (gate), H-E4-R (T@25 is I), H-E4a (P@25 is E), H-E4b (PT@25 is E with category M).
- Reading table (053 §6, first match): R0 gate fails; R0c any NT among the gate, P@25, PT@25; R1 P@25 E with category
  M; R2 PT@25 E with category M; R3 P@25 or PT@25 E (category P); R4 otherwise. A T@25 that is E is noted.
- Checks and descriptive: the uniform specificity |ln(U_P / U_B0)| <= specificity; the 2 x 2 interaction on rho
  (rho_B0 - rho_P) - (rho_T - rho_PT) with its SE; per (cell, mix) E2's descriptive quantities plus the order
  description (waiting pairs, overtakes, tail Q / P, the tail's long work share, the short P95 without the first C
  requests) and, from the last, the burst-free U', M', rho' and f' (descriptive, never a verdict).
- A formal session is analyzed only if it is the first valid one after at most one void attempt (053 §7); the result
  goes to a new results/stage_e/<id>/ with the inputs' sha256.

Usage:
    python benchmarks/stage_e4_analysis.py --session results/stage_e/<formal> --out results/stage_e/<new>/analysis.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))
import adv_analysis as aa  # noqa: E402
import stage_e2_analysis as s2a  # noqa: E402
import stage_e4_plan as e4p  # noqa: E402

REF = "B0@25"
CONTRASTS = ("T@25", "P@25", "PT@25")
ORDER = ("waiting_pairs", "overtakes", "tail_q_ms", "tail_p_ms", "tail_long_work_share", "short_p95_excl_first_c_ms")
READINGS = {
    "R0": "B0@25 did not reproduce H-B4 in the session; nothing to attribute",
    "R0c": "incomplete",
    "R1": "main cause: short requests waiting behind waiting long requests in FCFS order; serving the shorts first "
          "removes at least half of the log penalty (P@25 E, category M)",
    "R2": "main cause: the long requests' prefill work ahead of the shorts, the waiting longs (order) and the running "
          "long's budget together; the order alone removes less than half (PT@25 E, category M; P@25 not)",
    "R3": "partial: removing the long work ahead removes 20-50 % of the log penalty; the rest is not explained here",
    "R4": "neither the waiting order nor the long prefill budget is the main cause; the untested candidates remain "
          "(KV blocks held by running longs, step cost)",
}
T_NOTE = "T@25 is E in this session: 025's / 050's N was not reproduced"


class AnalysisError(RuntimeError):
    pass


def _order_values(rows: list, name: str, mix: str, key: str) -> list:
    return [(r.get("order") or {}).get(key) for r in rows if r["cell"] == name and r["mix"] == mix and r.get("valid")]


def describe(rows: list, name: str, mix: str) -> dict:
    """E2's descriptive quantities (stage_e2_analysis.describe) plus the order description, mean / SE over the 3 valid
    restarts (None with fewer or when one lacks the value)."""
    out = s2a.describe(rows, name, mix)
    for key in ORDER:
        v = _order_values(rows, name, mix, key)
        out[key] = aa._mean_se(v) if len(v) == aa.RESTARTS else None
    return out


def burst_free(rows: list, name: str) -> dict:
    """U', M', rho' from each run's short P95 without the first C requests (descriptive, 053 §5)."""
    def stats(mix):
        v = {r["restart"]: (r.get("order") or {}).get("short_p95_excl_first_c_ms") for r in rows
             if r["cell"] == name and r["mix"] == mix and r.get("valid")}
        return aa.cell_stats({k: x for k, x in v.items() if x is not None})
    U, M = stats("uniform"), stats("mixed")
    rho, rho_se = aa.rho_stats(U, M)
    return {"U": U and U["mean"], "M": M and M["mean"], "rho": rho, "rho_se": rho_se}


def table(g: str, vP: dict, vPT: dict) -> str:
    """053 §6's first matching row."""
    if g == "fails":
        return "R0"
    if g == "NT" or vP["verdict"] not in ("E", "I") or vPT["verdict"] not in ("E", "I"):
        return "R0c"
    if vP["verdict"] == "E" and vP["category"] == "M":
        return "R1"
    if vPT["verdict"] == "E" and vPT["category"] == "M":
        return "R2"
    if "E" in (vP["verdict"], vPT["verdict"]):
        return "R3"
    return "R4"


def _verdict(v: dict, *, want) -> dict:
    if v["verdict"] not in ("E", "I"):
        return {"verdict": "NT", "why": v["verdict"]}
    return {"verdict": "supported" if want(v) else "not supported", "E_or_I": v["verdict"],
            "category": v["category"]}


def analyze(rows: list, cfg: dict) -> dict:
    e = cfg["e4"]
    names = [name for name, _ in e4p.CELLS]
    cells = {name: s2a.cell(rows, name) for name in names}
    g = s2a.gate(rows, REF, e4p.C)
    vs = {c: s2a.versus(cells[c], cells[REF], e["m_effective"]) for c in CONTRASTS}
    if g["status"] != "passes":
        vs = {c: {**v, "verdict": "NT" if g["status"] == "NT" else "gate fails"} for c, v in vs.items()}
    spec = None
    if cells["P@25"]["U"] and cells[REF]["U"]:
        spec = {"value": math.log(cells["P@25"]["U"] / cells[REF]["U"])}
        spec["ok"] = abs(spec["value"]) <= e["specificity"] + aa.TOL
    keys = ("B0@25", "P@25", "T@25", "PT@25")
    inter = None
    if all(cells[k]["rho"] is not None for k in keys):
        inter = {"value": (cells["B0@25"]["rho"] - cells["P@25"]["rho"]) - (cells["T@25"]["rho"] - cells["PT@25"]["rho"]),
                 "se": math.sqrt(sum(cells[k]["rho_se"] ** 2 for k in keys))}
    hyp = {"H-E4-0": {"verdict": {"passes": "supported", "fails": "not supported"}.get(g["status"], "NT")},
           "H-E4-R": _verdict(vs["T@25"], want=lambda v: v["verdict"] == "I"),
           "H-E4a": _verdict(vs["P@25"], want=lambda v: v["verdict"] == "E"),
           "H-E4b": _verdict(vs["PT@25"], want=lambda v: v["verdict"] == "E" and v["category"] == "M")}
    row = table(g["status"], vs["P@25"], vs["PT@25"])
    reading = {"row": row, "reading": READINGS[row], "incomplete": row == "R0c"}
    if vs["T@25"]["verdict"] == "E":
        reading["t_note"] = T_NOTE
    bf = {name: burst_free(rows, name) for name in names}
    for name in CONTRASTS:
        r0, rc_ = bf[REF]["rho"], bf[name]["rho"]
        bf[name]["f"] = None if r0 in (None, 0) or rc_ is None else 1 - rc_ / r0
    return {"cells": cells, "gate": g, "versus": vs, "hypotheses": hyp, "row": reading, "uniform_specificity": spec,
            "interaction_policy_x_threshold": inter, "burst_free": bf,
            "descriptive": {f"{name}/{mix}": describe(rows, name, mix) for name in names for mix in e4p.MIX2},
            "allocator": {"status": aa.ALLOCATOR_STATUS, "waste_upper_bound": aa.ALLOCATOR_WASTE_BOUND,
                          "source": "024 A13"}}


def session_problems(path, *, pins: dict, cfg: dict, root=ROOT) -> list:
    """The session is a finished, env-valid formal E4 session of this harness, config and design, not stopped, directly
    under results/stage_e, and the first valid one after at most one void attempt (053 §7)."""
    path = Path(path)
    s, plan = e4p.e2p._read_json(path / "session.json"), e4p.e2p._read_json(path / "plan.json")
    if not isinstance(s, dict) or not isinstance(plan, dict):
        return [f"{path}: no readable session.json / plan.json"]
    if (s.get("stage"), s.get("mode"), s.get("status")) != (e4p.STAGE, "formal", "finished"):
        return [f"{path.name}: not a finished formal E4 session"]
    problems = []
    if path.resolve().parent != Path(root).resolve().joinpath(*e4p.RESULTS):
        problems.append(f"{path}: not results/stage_e/<session id>")
    if s.get("env_valid") is not True or s.get("stopped"):
        problems.append(f"{path.name}: env-invalid or stopped ({s.get('stopped')}): void, one rerun (053 §7)")
    if s.get("harness_sha256") != e4p.harness_sha256() or s.get("plan_sha256") != e4p.sha256_json(plan):
        problems.append(f"{path.name}: harness_sha256 / plan_sha256 do not match")
    if s.get("stage_e4_sha256") != e4p.config_sha256(cfg):
        problems.append(f"{path.name}: configs/stage_e4.toml's content changed since the session")
    try:
        want = e4p.build_plan(pins, cfg, mode="formal", root=root)
        if e4p._without(plan, "pins_sha256") != e4p._without(want, "pins_sha256"):
            problems.append(f"{path.name}: plan.json is not build_plan's formal plan")
    except e4p.PlanError as exc:
        problems.append(f"{path.name}: build_plan refuses its formal plan ({exc})")
    earlier = [x for x in e4p.formal_attempts(root)
               if x["dir"].resolve() != path.resolve() and x["started_at"] < (s.get("started_at") or "")]
    if len(earlier) > 1 or any(x["valid"] for x in earlier):
        problems.append(f"{path.name}: earlier formal E4 attempts {[x['dir'].name for x in earlier]}")
    return problems


def out_problems(out, root=ROOT) -> list:
    out = Path(out).resolve()
    if out.parent.parent != Path(root).resolve().joinpath(*e4p.RESULTS):
        return [f"{out} is not results/stage_e/<new session>/<file>"]
    return [f"{out.parent} already exists (a new session directory only)"] if out.parent.exists() else []


def main(argv: list | None = None) -> int:  # pragma: no cover - thin CLI
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session", required=True)
    parser.add_argument("--out", required=True, help="results/stage_e/<new id>/analysis.json")
    args = parser.parse_args(argv)
    session = Path(args.session)
    bad = out_problems(args.out)
    if bad:
        print("stage_e4_analysis: --out " + "; ".join(bad), file=sys.stderr)
        return 2
    pins = tomllib.loads((ROOT / "configs" / "pins.toml").read_text())
    cfg = tomllib.loads(e4p.CONFIG.read_text())
    problems = session_problems(session, pins=pins, cfg=cfg)
    if problems:
        print("stage_e4_analysis: " + "; ".join(problems), file=sys.stderr)
        return 2
    rows = [json.loads(x) for x in (session / "rows.jsonl").read_text().splitlines() if x.strip()]
    out = {**analyze(rows, cfg), "session": session.name, "harness_sha256": e4p.harness_sha256(),
           "inputs_sha256": {n: hashlib.sha256((session / n).read_bytes()).hexdigest()
                             for n in ("session.json", "plan.json", "rows.jsonl")}}
    Path(args.out).parent.mkdir(parents=True)
    Path(args.out).write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({"row": out["row"]["row"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
