#!/usr/bin/env python3
"""Stage E4 plans (decision 053): is the 2K C 25 H-B4 penalty mainly short requests waiting behind long requests'
prefill work in vLLM's FCFS order? A 2 x 2 at L 2048, C 25, KV 4 GiB: scheduling policy (FCFS / priority) x long
prefill threshold (none / 512). Every server is 024's observed B0 (Core B's argv, --kv-cache-memory-bytes, the OTLP
and iteration-log flags) plus its condition; the client is Core B's `vllm bench serve` plus a request-id prefix, and in
P / PT mixed the same bench through benchmarks/bench_priority.py (the long requests carry priority long_priority, the
shorts vLLM's default 0); one bench per boot (024).

Conditions:
- B0 and T: exactly stage_e2_plan.server_argv_for("B0" / "T") (T = 512, pins [advanced]).
- P / PT: B0 / T plus --scheduling-policy priority (vLLM 0.30.0's own policy: the waiting queue is ordered by
  (priority, arrival); a running request that cannot get blocks preempts the lowest-priority running one).
Cells (uniform and mixed, 3 restarts): B0@25, T@25, P@25, PT@25. 24 boots, each restart block shuffled with
Random(sha256("<seed>:stage_e:E4:block:<r>")).
Timeouts: capacity_plan.bench_timeout_s(2048, mix, 25, TAU1_S), doubled for T, P and PT (039 / 041's rule for a
changed scheduler).
Mixed: the pinned data/core_b/mixed-2048.jsonl (--disable-shuffle).
Formal plans need freeze.e4 and the passed smoke: finished, smoke.ok with every SMOKE (cell, mix) covered, env valid, a
WSL CUDA host, this harness, its plan exactly build_plan's smoke plan, its dataset the pinned one and its measured block
counts the expected ones (053 §7).

Usage:
    python benchmarks/stage_e4_plan.py --mode smoke --out plan.json
    python benchmarks/stage_e4_plan.py --mode formal --out plan.json
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))
import adv_plan as ap  # noqa: E402
import capacity_plan as cp  # noqa: E402
import core_b_plan as bp  # noqa: E402
import coreb_smoke as smoke  # noqa: E402
import run_adv as ra  # noqa: E402
import stage_e2_plan as e2p  # noqa: E402
from run_core_a import sha256_json  # noqa: E402

SCHEMA_VERSION = 1
STAGE = "E4"
PORT = e2p.PORT
CONFIG = ROOT / "configs" / "stage_e4.toml"
RESULTS = ("results", "stage_e")
CONDITIONS = ("B0", "T", "P", "PT")
BASE = {"B0": "B0", "T": "T", "P": "B0", "PT": "T"}     # the E2 server each condition starts from
PRIORITY = ("P", "PT")
CHUNKED = ("T", "PT")
MIX2 = ("uniform", "mixed")
C = 25
CELLS = (("B0@25", "B0"), ("T@25", "T"), ("P@25", "P"), ("PT@25", "PT"))
SMOKE = tuple((cell, mix) for cell, _ in CELLS for mix in MIX2)
SMOKE_N = 20
WATCHED_KEYS = e2p.WATCHED_KEYS + ("scheduling_policy",)
WRAPPER = "benchmarks/bench_priority.py"
HARNESS_FILES = ("benchmarks/stage_e4_plan.py", "benchmarks/run_stage_e4.py", "benchmarks/stage_e4_analysis.py",
                 WRAPPER)
CONFIG_KEYS = {"schema_version": None, "freeze": {"e4", "smoke_e4"},
               "e4": {"seed", "L", "C", "restarts", "long_priority", "long_min_tokens", "expected_blocks",
                      "m_effective", "specificity", "cap_hours"}}


class PlanError(bp.PlanError):
    pass


def harness_sha256(root=ROOT) -> str:
    h = hashlib.sha256()
    for rel in HARNESS_FILES:
        h.update(rel.encode() + b"\0" + (Path(root) / rel).read_bytes() + b"\0")
    return h.hexdigest()


# ---------------------------------------------------------------- config

def config_problems(cfg: dict, pins: dict) -> list:
    if set(cfg) != set(CONFIG_KEYS):
        return [f"top-level keys {sorted(cfg)} are not {sorted(CONFIG_KEYS)}"]
    problems = [f"[{t}] keys {sorted(cfg[t])} are not {sorted(k)}" for t, k in CONFIG_KEYS.items()
                if k is not None and set(cfg[t]) != k]
    if problems:
        return problems
    e, sb = cfg["e4"], pins["stage_b"]
    if (e["seed"], e["L"], e["C"], e["restarts"]) != (bp.SEED, 2048, C, ap.RESTARTS):
        problems.append("e4 seed / L / C / restarts are not 053's (20261008, 2048, 25, 3)")
    if type(e["long_priority"]) is not int or e["long_priority"] <= 0:
        problems.append("e4.long_priority must be an int > 0 (the shorts keep vLLM's default 0; lower is served first)")
    if not 2048 - bp.N_GEN < e["long_min_tokens"] <= bp.LONG_INPUT:
        problems.append(f"e4.long_min_tokens {e['long_min_tokens']} does not split 1,920 from {bp.LONG_INPUT}")
    want = {c: sb["num_gpu_blocks"] for c in CONDITIONS}
    eb = e["expected_blocks"]
    if set(eb) != set(CONDITIONS) or any(type(eb[k]) is not int or eb[k] != v for k, v in want.items()):
        problems.append(f"e4.expected_blocks {eb} are not {want} (KV 4 GiB for every condition)")
    if (e["m_effective"], e["specificity"]) != (0.20, 0.10):
        problems.append("e4.m_effective / specificity are not 053's (0.20, 0.10)")
    f = cfg["freeze"]
    if not isinstance(f["e4"], bool) or not isinstance(f["smoke_e4"], str):
        problems.append("freeze.e4 must be a bool and freeze.smoke_e4 a string")
    elif f["e4"] and not f["smoke_e4"]:
        problems.append("freeze.smoke_e4 must name the passed smoke once freeze.e4 is true")
    return problems


def config_sha256(cfg: dict) -> str:
    """configs/stage_e4.toml's content without [freeze] (comments and the freeze never change a plan)."""
    return sha256_json({k: v for k, v in cfg.items() if k != "freeze"})


# ---------------------------------------------------------------- conditions

def server_argv_for(cond: str, pins: dict, *, gdn_prefill_backend: str, gpu_memory_utilization: str,
                    port: int = PORT, vllm_bin: str = "{vllm}", base_env=None) -> tuple:
    """E2's B0 / T server (stage_e2_plan, frozen) plus, for P / PT, --scheduling-policy priority."""
    if cond not in CONDITIONS:
        raise PlanError(f"unknown condition {cond!r}; 053 defines {CONDITIONS}")
    argv, env = e2p.server_argv_for(BASE[cond], pins, {}, gdn_prefill_backend=gdn_prefill_backend,
                                    gpu_memory_utilization=gpu_memory_utilization, port=port, vllm_bin=vllm_bin,
                                    base_env=base_env)
    if cond in PRIORITY:
        argv = argv + ["--scheduling-policy", "priority"]
    return argv, env


def threshold(cond: str, pins: dict) -> int | None:
    return pins["advanced"]["long_prefill_token_threshold"] if cond in CHUNKED else None


def expected_nondefault(cond: str, pins: dict) -> dict:
    """The watched non-default args a condition's server must log, and only these."""
    want = e2p.expected_nondefault(BASE[cond], pins, {})
    if cond in PRIORITY:
        want["scheduling_policy"] = "priority"
    return want


def parse_watched(log_text: str) -> dict | None:
    m = ra._RE_NONDEFAULT.search(log_text)
    if not m:
        return None
    out = {}
    for key in WATCHED_KEYS:
        v = re.search(ra._RE_VALUE.format(key=key), m.group(1))
        if v:
            out[key] = ast.literal_eval(v.group(1))
    return out


def manipulation_problems(log_text: str, cond: str, pins: dict) -> tuple:
    """(log facts, watched non-default args, problems): FLASH_ATTN and exactly the condition's non-default args."""
    facts = smoke.parse_server_log(log_text)
    problems = []
    if facts.get("attention_backend") != "FLASH_ATTN":
        problems.append(f"attention backend {facts.get('attention_backend')!r} != FLASH_ATTN (003, §4)")
    got = parse_watched(log_text)
    if got is None:
        return facts, None, problems + ["no non-default args line in the server log (024 manipulation check)"]
    want = expected_nondefault(cond, pins)
    for k in WATCHED_KEYS:
        if k in want and (k not in got or type(got[k]) is not type(want[k]) or got[k] != want[k]):
            problems.append(f"non-default args {k} = {got.get(k, '<absent>')!r}; condition {cond} needs {want[k]!r}")
        elif k not in want and k in got:
            problems.append(f"non-default args carry {k} = {got[k]!r}, which condition {cond} must not set")
    return facts, got, problems


# ---------------------------------------------------------------- clients

def request_id_prefix(cell: str, mix: str, restart: int) -> str:
    return f"e4-{cell.replace('@', '-c')}-{mix}-r{restart}-"


def uses_wrapper(cond: str, mix: str) -> bool:
    return cond in PRIORITY and mix == "mixed"


def bench_argv_for(pins: dict, cfg: dict, *, cond: str, mix: str, prefix: str, result_dir: str, result_filename: str,
                   datasets: dict, record: str, vllm_bin: str = "{vllm}", root=ROOT) -> list:
    """E2's client (Core B's bench, frozen); P / PT mixed run it through bench_priority.py with the venv's python."""
    argv = e2p.bench_argv_for(pins, mix=mix, C=C, prefix=prefix, result_dir=result_dir,
                              result_filename=result_filename, datasets=datasets, vllm_bin=vllm_bin)
    if not uses_wrapper(cond, mix):
        return argv
    python = "{python}" if vllm_bin == "{vllm}" else str(Path(vllm_bin).with_name("python"))
    e = cfg["e4"]
    return [python, str(Path(root) / WRAPPER), "--long-min-tokens", str(e["long_min_tokens"]), "--long-priority",
            str(e["long_priority"]), "--record", record, "--"] + argv[1:]


def timeout_s(cond: str, mix: str) -> int:
    t = cp.bench_timeout_s(2048, mix, C, cp.TAU1_S)
    return 2 * t if cond != "B0" else t


# ---------------------------------------------------------------- plans

def _cond(cell: str) -> str:
    return next(c for name, c in CELLS if name == cell)


def _boot(cell: str, mix: str, restart: int, block: int) -> dict:
    cond = _cond(cell)
    return {"block": block, "cell": cell, "cond": cond, "C": C, "L": 2048, "mix": mix, "restart": restart,
            "N": bp.num_prompts(C), "warmup": bp.num_warmups(C), "timeout_s": timeout_s(cond, mix),
            "prefix": request_id_prefix(cell, mix, restart), "dataset": "mixed:2048" if mix == "mixed" else None,
            "wrapper": uses_wrapper(cond, mix)}


def build_plan(pins: dict, cfg: dict, *, mode: str, pins_sha256: str | None = None, root=ROOT) -> dict:
    """mode "smoke" (SMOKE, one boot each, built under run_capacity.mini_num_prompts(SMOKE_N): smoke_plan) or
    "formal" (every cell x mix x 3 restarts; needs freeze.e4 and the passed smoke under root)."""
    if mode not in ("smoke", "formal"):
        raise PlanError(f"unknown mode {mode!r}")
    problems = config_problems(cfg, pins)
    if problems:
        raise PlanError("configs/stage_e4.toml: " + "; ".join(dict.fromkeys(problems)))
    e = cfg["e4"]
    if mode == "formal":
        if cfg["freeze"]["e4"] is not True:
            raise PlanError("formal E4 plans need freeze.e4 = true (053 §7)")
        evidence = smoke_problems(Path(root).joinpath(*RESULTS, cfg["freeze"]["smoke_e4"]), pins, cfg)
        if evidence:
            raise PlanError("formal E4 plans need the passed smoke first: " + "; ".join(evidence))
        boots = []
        for r in range(1, e["restarts"] + 1):
            block = [(cell, mix) for cell, _ in CELLS for mix in MIX2]
            random.Random(int(hashlib.sha256(f"{e['seed']}:stage_e:E4:block:{r}".encode()).hexdigest(), 16)).shuffle(
                block)
            boots += [_boot(cell, mix, r, r) for cell, mix in block]
    else:
        boots = [_boot(cell, mix, 1, 1) for cell, mix in SMOKE]
    return {"schema_version": SCHEMA_VERSION, "stage": STAGE, "mode": mode, "decision": "053", "seed": e["seed"],
            "derived_from": ap.DERIVED_FROM, "pins_sha256": pins_sha256, "stage_e4_sha256": config_sha256(cfg),
            "harness_sha256": harness_sha256(), "expected_blocks": dict(e["expected_blocks"]),
            "block_size": pins["stage_b"]["block_size"],
            "thresholds": {c: threshold(c, pins) for c in CONDITIONS if threshold(c, pins)},
            "priority": {"policy": {c: "priority" if c in PRIORITY else "fcfs" for c in CONDITIONS},
                         "long_priority": e["long_priority"], "long_min_tokens": e["long_min_tokens"]},
            "datasets_sha256": {"mixed:2048": pins["core_b"]["mix_dataset_sha256"]["2048"]},
            "cap_s": e["cap_hours"] * 3600 if mode == "formal" else None, "boots": boots}


def formal_attempts(root=ROOT) -> list:
    """Every formal E4 attempt under results/stage_e, oldest first (053 §7: one rerun of a void session, only the first
    valid one analyzed); same rules as stage_e2_plan.formal_attempts."""
    out = []
    base = Path(root).joinpath(*RESULTS)
    dirs = {f.parent for name in ("session.json", "plan.json") for f in base.rglob(name)} - {base}
    for d in sorted(dirs):
        s = e2p._read_json(d / "session.json")
        if not isinstance(s, dict) and not any(x.name != "plan.json" for x in d.iterdir()):
            continue
        head = s if isinstance(s, dict) else e2p._read_json(d / "plan.json")
        if not isinstance(head, dict) or (head.get("stage"), head.get("mode")) != (STAGE, "formal"):
            continue
        s = s if isinstance(s, dict) else {}
        if s.get("status") == "refused":
            continue
        valid = s.get("status") == "finished" and s.get("env_valid") is True and not s.get("stopped")
        out.append({"dir": d, "started_at": s.get("started_at") or "", "valid": valid})
    return sorted(out, key=lambda a: (a["started_at"], str(a["dir"])))


def smoke_plan(pins: dict, cfg: dict, *, pins_sha256: str | None = None) -> dict:
    import run_capacity as rc
    with rc.mini_num_prompts(SMOKE_N):
        return build_plan(pins, cfg, mode="smoke", pins_sha256=pins_sha256)


def _without(plan: dict, *keys) -> dict:
    return {k: v for k, v in plan.items() if k not in keys}


def smoke_problems(path, pins: dict, cfg: dict) -> list:
    """053 §7's freeze evidence: the smoke at path is a finished, passed run of this design."""
    path = Path(path)
    try:
        s = json.loads((path / "session.json").read_text())
        plan = json.loads((path / "plan.json").read_text())
    except (OSError, ValueError) as exc:
        return [f"{path.name}: no readable session.json / plan.json ({exc})"]
    problems = []
    sm = s.get("smoke") or {}
    if (s.get("stage"), s.get("mode"), s.get("status"), sm.get("ok")) != (STAGE, "smoke", "finished", True):
        problems.append(f"{path.name}: not a finished, passed E4 smoke")
    if s.get("env_valid") is not True:
        problems.append(f"{path.name}: env not valid ({s.get('env_flags')})")
    if s.get("vllm_version") != pins["vllm"]["version"]:
        problems.append(f"{path.name}: ran vLLM {s.get('vllm_version')!r}, not the pinned {pins['vllm']['version']}")
    problems += [f"{path.name}: {p}" for p in e2p.host_problems(s.get("host"))]
    if s.get("harness_sha256") != harness_sha256():
        problems.append(f"{path.name}: ran another harness (harness_sha256)")
    if s.get("plan_sha256") != sha256_json(plan):
        problems.append(f"{path.name}: plan.json is not the plan the smoke ran (plan_sha256)")
    try:
        want = smoke_plan(pins, cfg)
    except PlanError as exc:
        return problems + [f"{path.name}: no smoke plan under this config ({exc})"]
    if _without(plan, "pins_sha256") != _without(want, "pins_sha256"):
        problems.append(f"{path.name}: its plan is not build_plan's smoke plan under this config")
    if s.get("datasets_sha256") != want["datasets_sha256"]:
        problems.append(f"{path.name}: its dataset is not the pinned one ({s.get('datasets_sha256')})")
    if sorted(map(tuple, sm.get("covered") or [])) != sorted(SMOKE):
        problems.append(f"{path.name}: the smoke did not cover every SMOKE (cell, mix)")
    if sm.get("measured_blocks") != {c: want["expected_blocks"][c] for c in CONDITIONS}:
        problems.append(f"{path.name}: measured blocks {sm.get('measured_blocks')} are not the expected ones")
    return problems


def main(argv: list | None = None) -> int:  # pragma: no cover - thin CLI
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", required=True, choices=["smoke", "formal"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    raw = (ROOT / "configs" / "pins.toml").read_bytes()
    pins, cfg = tomllib.loads(raw.decode()), tomllib.loads(CONFIG.read_text())
    try:
        if args.mode == "smoke":
            plan = smoke_plan(pins, cfg, pins_sha256=hashlib.sha256(raw).hexdigest())
        else:
            plan = build_plan(pins, cfg, mode="formal", pins_sha256=hashlib.sha256(raw).hexdigest())
    except PlanError as exc:
        print(f"stage_e4_plan: {exc}", file=sys.stderr)
        return 2
    Path(args.out).write_text(json.dumps(plan, indent=1) + "\n")
    print(json.dumps({"mode": args.mode, "boots": len(plan["boots"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
