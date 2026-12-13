"""Tests for Stage E4 (decision 053): the plan (conditions, argv, the 2 x 2 cells, the freeze rules), the priority client
wrapper, the runner against E2's fake WSL (no GPU: the smoke's pass conditions and masking, the priority manipulation
check, the order description) and the analysis (verdicts, hypotheses and the reading table on synthetic rows)."""

import dataclasses
import hashlib
import json
import math
import re
import tomllib
from pathlib import Path

import pytest

import bench_priority as bpri
import core_b_plan as bp
import run_stage_e4 as re4
import stage_e4_analysis as a4
import stage_e4_plan as e4
import test_run_stage_e2 as t2

ROOT = Path(__file__).resolve().parent.parent
PINS = tomllib.loads((ROOT / "configs" / "pins.toml").read_text())
CFG = tomllib.loads((ROOT / "configs" / "stage_e4.toml").read_text())
SB = PINS["stage_b"]


def argv_for(cond):
    return e4.server_argv_for(cond, PINS, gdn_prefill_backend=SB["gdn_prefill_backend"],
                              gpu_memory_utilization=SB["gpu_memory_utilization"], vllm_bin="/v/bin/vllm",
                              base_env={"PATH": "/usr/bin"})[0]


# ---------------------------------------------------------------- plan

def test_the_config_is_valid_and_not_frozen_before_the_smoke():
    assert e4.config_problems(CFG, PINS) == []
    assert CFG["freeze"] == {"e4": False, "smoke_e4": ""} or CFG["freeze"]["e4"] is True
    bad = {**CFG, "e4": {**CFG["e4"], "C": 8}}
    assert e4.config_problems(bad, PINS)
    bad = {**CFG, "e4": {**CFG["e4"], "long_min_tokens": 1920}}
    assert e4.config_problems(bad, PINS)
    bad = {**CFG, "e4": {**CFG["e4"], "long_priority": 0}}
    assert e4.config_problems(bad, PINS)


def test_servers_are_e2s_b0_and_t_plus_the_priority_policy():
    b0, t, p, pt = (argv_for(c) for c in e4.CONDITIONS)
    assert "--scheduling-policy" not in b0 and "--scheduling-policy" not in t
    assert p == b0 + ["--scheduling-policy", "priority"] and pt == t + ["--scheduling-policy", "priority"]
    assert "--long-prefill-token-threshold" in t and "--long-prefill-token-threshold" not in b0
    assert dict(zip(pt, pt[1:]))["--long-prefill-token-threshold"] == "512"
    with pytest.raises(e4.PlanError):
        argv_for("PC")


def _log(nd):
    return (f"1 (APIServer pid=1) INFO non-default args: {nd!r}\n"
            "2 (EngineCore pid=2) INFO [cuda.py:478] Using AttentionBackendEnum.FLASH_ATTN backend.\n")


@pytest.mark.parametrize("cond", e4.CONDITIONS)
def test_the_manipulation_check_needs_exactly_the_conditions_args(cond):
    want = e4.expected_nondefault(cond, PINS)
    assert ("scheduling_policy" in want) is (cond in e4.PRIORITY)
    assert e4.manipulation_problems(_log(want), cond, PINS)[2] == []
    if cond in e4.PRIORITY:
        assert e4.manipulation_problems(_log({k: v for k, v in want.items() if k != "scheduling_policy"}),
                                        cond, PINS)[2]
    else:
        assert e4.manipulation_problems(_log({**want, "scheduling_policy": "priority"}), cond, PINS)[2]


def test_only_priority_mixed_benches_go_through_the_wrapper():
    ds = {"mixed:2048": "/d/mixed-2048.jsonl"}
    kw = dict(prefix="x-", result_dir="/r", result_filename="f.json", datasets=ds, record="/r/t.priority.json",
              vllm_bin="/v/bin/vllm", root=Path("/repo"))
    for cond in e4.CONDITIONS:
        for mix in e4.MIX2:
            argv = e4.bench_argv_for(PINS, CFG, cond=cond, mix=mix, **kw)
            plain = e4.e2p.bench_argv_for(PINS, mix=mix, C=25, prefix="x-", result_dir="/r",
                                          result_filename="f.json", datasets=ds, vllm_bin="/v/bin/vllm")
            if cond in e4.PRIORITY and mix == "mixed":
                i = argv.index("--")
                assert argv[:2] == ["/v/bin/python", "/repo/benchmarks/bench_priority.py"]
                assert argv[i + 1:] == plain[1:] and argv[i + 1:i + 3] == ["bench", "serve"]
                assert dict(zip(argv, argv[1:]))["--long-priority"] == "1"
            else:
                assert argv == plain


def test_smoke_and_formal_plans():
    s = e4.smoke_plan(PINS, CFG)
    assert [(b["cell"], b["mix"]) for b in s["boots"]] == list(e4.SMOKE) and len(s["boots"]) == 8
    assert {b["N"] for b in s["boots"]} == {20}
    assert [b["wrapper"] for b in s["boots"]] == [False, False, False, False, False, True, False, True]
    assert s["priority"]["policy"] == {"B0": "fcfs", "T": "fcfs", "P": "priority", "PT": "priority"}
    assert s["thresholds"] == {"T": 512, "PT": 512}
    with pytest.raises(e4.PlanError, match="freeze.e4"):
        e4.build_plan(PINS, {**CFG, "freeze": {"e4": False, "smoke_e4": ""}}, mode="formal")
    with pytest.raises(e4.PlanError, match="passed smoke"):
        e4.build_plan(PINS, {**CFG, "freeze": {"e4": True, "smoke_e4": "missing"}}, mode="formal",
                      root=Path("/nonexistent"))


def test_timeouts_double_for_every_changed_scheduler():
    base = e4.timeout_s("B0", "mixed")
    assert all(e4.timeout_s(c, "mixed") == 2 * base for c in ("T", "P", "PT"))


# ---------------------------------------------------------------- the client wrapper

@dataclasses.dataclass
class Req:
    prompt: str
    prompt_len: int
    expected_output_len: int = 128
    request_overrides: dict | None = None


def test_the_wrapper_marks_exactly_the_long_requests_and_keeps_the_rest():
    reqs = [Req("a", 1920), Req("b", 32640), Req("c", 1920, request_overrides={"x": 1}),
            Req("d", 32640, request_overrides={"y": 2})]
    out, rec = bpri.assign(reqs, min_tokens=2049, priority=1)
    assert [r.prompt for r in out] == ["a", "b", "c", "d"]
    assert [r.request_overrides for r in out] == [None, {"priority": 1}, {"x": 1}, {"y": 2, "priority": 1}]
    assert rec == {"n": 4, "min_tokens": 2049, "priority": 1, "long_indices": [1, 3], "long_prompt_lens": [32640, 32640],
                   "short_with_priority": 0}
    assert reqs[1].request_overrides is None                               # the sampled objects are not mutated
    args, rest = bpri.parse(["--long-min-tokens", "2049", "--long-priority", "1", "--record", "/r", "--", "bench",
                             "serve", "--x"])
    assert (args.long_min_tokens, args.long_priority, rest) == (2049, 1, ["bench", "serve", "--x"])
    with pytest.raises(SystemExit):
        bpri.parse(["--long-min-tokens", "2049", "--long-priority", "1", "--record", "/r", "--", "serve"])


def test_priority_problems():
    boot = {"wrapper": True, "N": 4}
    lens = [1920, 32640, 1920, 32640]
    good = {"n": 4, "priority": 1, "min_tokens": 2049, "long_indices": [1, 3], "short_with_priority": 0}
    kw = dict(long_priority=1, min_tokens=2049)
    assert re4.priority_problems(boot, good, lens, **kw) == []
    assert re4.priority_problems(boot, None, lens, **kw)
    assert re4.priority_problems(boot, {**good, "long_indices": [1]}, lens, **kw)
    assert re4.priority_problems(boot, {**good, "priority": 2}, lens, **kw)
    assert re4.priority_problems(boot, {**good, "short_with_priority": 1}, lens, **kw)
    assert re4.priority_problems(boot, {**good, "long_indices": []}, [1920] * 4, **kw)   # an empty manipulation
    assert re4.priority_problems({"wrapper": False, "N": 4}, None, lens, **kw) == []
    assert re4.priority_problems({"wrapper": False, "N": 4}, good, lens, **kw)


# ---------------------------------------------------------------- the order description

def _req(idx, cls, arrival, Q, P, ttft=None, tokens=None):
    return {"idx": idx, "cls": cls, "arrival": arrival, "F_ms": 0.0, "Q_ms": Q, "P_ms": P,
            "client_ttft_ms": ttft if ttft is not None else Q + P,
            "prompt_tokens": tokens or (32640 if cls == "long" else 1920)}


def test_order_stats_counts_overtakes_of_waiting_longs_and_the_tail_long_work():
    # a long prefilling over [0, 6]; a long waiting from 0.5 (admitted at 6); a short arriving at 1:
    # FCFS: the short waits behind both (admitted at 12); priority: it overtakes the waiting long (admitted at 6)
    fcfs = [_req(0, "long", 0.0, 0.0, 6000), _req(1, "long", 0.5, 5500, 6000), _req(2, "short", 1.0, 11000, 400)]
    prio = [_req(0, "long", 0.0, 0.0, 6000), _req(1, "long", 0.5, 5900, 6000), _req(2, "short", 1.0, 5000, 400)]
    f, p = re4.order_stats(fcfs, C=0), re4.order_stats(prio, C=0)
    assert (f["waiting_pairs"], f["overtakes"]) == (1, 0) and (p["waiting_pairs"], p["overtakes"]) == (1, 1)
    assert f["tail_q_ms"] == 11000 and f["tail_long_work_share"] == 1.0
    uni = re4.order_stats([_req(i, "short", 0.1 * i, 0.0, 600) for i in range(30)], C=25)
    assert uni["waiting_pairs"] == 0 and uni["tail_long_work_share"] is None
    assert uni["short_p95_excl_first_c_ms"] == 600


# ---------------------------------------------------------------- runner against the fake WSL

class World(t2.World):
    """E2's fake WSL; the server logs scheduling_policy when started with it, and a wrapper bench writes its record."""

    def popen(self, argv, env, log_path):
        proc = super().popen(argv, env, log_path)
        if "--scheduling-policy" in argv and "scheduling_policy" not in self.drop.get(self.label, ()):
            text = Path(log_path).read_text()
            m = re.search(r"non-default args: (\{.*\})", text)
            nd = {**eval(m.group(1)), "scheduling_policy": argv[argv.index("--scheduling-policy") + 1]}  # noqa: S307
            Path(log_path).write_text(text.replace(m.group(1), repr(nd)))
        return proc

    def run_bench(self, argv, log_path, env, timeout_s):
        out = super().run_bench(argv, log_path, env, timeout_s)
        a = dict(zip(argv, argv[1:]))
        if "--record" in a and not getattr(self, "no_record", False):
            n = int(a["--num-prompts"])
            lens = [bp.LONG_INPUT if i % 10 == 5 else 1920 for i in range(n)]
            Path(a["--record"]).write_text(json.dumps(
                {"n": n, "min_tokens": int(a["--long-min-tokens"]), "priority": int(a["--long-priority"]),
                 "long_indices": [i for i, x in enumerate(lens) if x == bp.LONG_INPUT],
                 "long_prompt_lens": [x for x in lens if x == bp.LONG_INPUT], "short_with_priority": 0}))
        return out


def setup(tmp_path):
    root = tmp_path / "repo"
    d = root / "data"
    d.mkdir(parents=True)
    (d / "mixed-2048.jsonl").write_text("mixed\n")
    ds = {"mixed:2048": str(d / "mixed-2048.jsonl")}
    pins = json.loads(json.dumps(PINS))
    pins["core_b"]["mix_dataset_sha256"]["2048"] = hashlib.sha256(Path(ds["mixed:2048"]).read_bytes()).hexdigest()
    return root, ds, pins


def run(tmp_path, plan, *, mode, world=None, sid="s", root=None, ds=None, pins=None, cfg=CFG):
    if root is None:
        root, ds, pins = setup(tmp_path)
    w = world or World(tmp_path / f"w-{sid}")
    stamp = iter(range(10 ** 6))
    s = re4.run_session(plan, pins=pins, cfg=cfg, pins_sha256="p" * 64, out_dir=root / "results" / "stage_e" / sid,
                        session_id=sid, mode=mode, popen=w.popen, signal_group=w.signal_group,
                        group_alive=w.group_alive, http_get=w.http_get, run_bench=w.run_bench,
                        gpu_sample=w.gpu_sample, compute_apps=w.compute_apps, shared_usage=w.shared_usage,
                        lock_held_check=lambda: True, gpu_lock_held=True, capture_env=t2.Env(), datasets=ds,
                        receiver_factory=lambda raw, spans, prefix: t2.Receiver(w, prefix), vllm_bin="/v/bin/vllm",
                        base_env=t2.BASE_ENV, toolchain_check=lambda env: [], sample_interval=None, now=w.now,
                        sleep=w.sleep, wall=w.wall, clock=lambda: f"2026-12-13T{sid}-{next(stamp):06d}",
                        repo_root=root, expected_plan=plan)
    return s, root, w


def test_a_smoke_session_passes_and_masks_its_latencies(tmp_path):
    root, ds, pins = setup(tmp_path)
    plan = e4.smoke_plan(pins, CFG)
    s, root, w = run(tmp_path, plan, mode="smoke", sid="smoke-e4", root=root, ds=ds, pins=pins)
    sm = s["smoke"]
    assert sm["ok"] is True, sm["checks"]
    assert s["outcomes"] == {"boots": 8, "valid": 8, "skipped": 0}
    assert sm["measured_blocks"] == {"B0": 248, "T": 248, "P": 248, "PT": 248}
    assert len(sm["priority_long_indices"]) == 2 and all(v == [5, 15] for v in sm["priority_long_indices"].values())
    out = root / "results" / "stage_e" / "smoke-e4"
    for pattern in ("*.bench.json", "*.metrics.*.txt", "*.steps.jsonl", "*.series.jsonl"):
        assert not list((out / "raw").glob(pattern)), pattern
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    assert not any("short_class_p95_ttft_ms" in r or "order" in r for r in rows)
    assert e4.smoke_problems(out, pins, CFG) == []


@pytest.mark.parametrize("what", ["no_record", "drop_policy"])
def test_the_smoke_fails_without_the_priority_manipulation(tmp_path, what):
    root, ds, pins = setup(tmp_path)
    plan = e4.smoke_plan(pins, CFG)
    drop = {"b1-P-c25-mixed-r1": ("scheduling_policy",)} if what == "drop_policy" else None
    w = World(tmp_path / "w", drop=drop)
    w.no_record = what == "no_record"
    s, _, _ = run(tmp_path, plan, mode="smoke", world=w, sid="smoke-e4", root=root, ds=ds, pins=pins)
    assert s["smoke"]["ok"] is False and s["smoke"]["checks"]["every_boot_valid"] is False


def test_a_formal_session_runs_every_boot_and_its_rows_carry_the_order_description(tmp_path):
    root, ds, pins = setup(tmp_path)
    smoke = e4.smoke_plan(pins, CFG)
    run(tmp_path, smoke, mode="smoke", sid="smoke-e4", root=root, ds=ds, pins=pins)
    cfg = {**CFG, "freeze": {"e4": True, "smoke_e4": "smoke-e4"}}
    plan = e4.build_plan(pins, cfg, mode="formal", root=root)
    assert len(plan["boots"]) == 24 and plan["cap_s"] == 4 * 3600
    blocks = [[(b["cell"], b["mix"]) for b in plan["boots"] if b["block"] == r] for r in (1, 2, 3)]
    assert all(sorted(b) == sorted(e4.SMOKE) for b in blocks) and len({tuple(b) for b in blocks}) == 3
    s, root, w = run(tmp_path, plan, mode="formal", sid="formal-e4", root=root, ds=ds, pins=pins, cfg=cfg)
    assert s["outcomes"] == {"boots": 24, "valid": 24, "skipped": 0} and s["status"] == "finished"
    rows = [json.loads(x) for x in (root / "results" / "stage_e" / "formal-e4" / "rows.jsonl").read_text().splitlines()]
    assert all(isinstance(r["order"], dict) for r in rows)
    assert all(r["manip"]["priority_ok"] is True for r in rows)
    assert {r["manip"]["scheduling_policy"] for r in rows if r["cond"] in e4.PRIORITY} == {"priority"}
    assert {r["manip"]["scheduling_policy"] for r in rows if r["cond"] not in e4.PRIORITY} == {"fcfs"}
    assert a4.session_problems(root / "results" / "stage_e" / "formal-e4", pins=pins, cfg=cfg, root=root) == []
    with pytest.raises(re4.RunError, match="already exist"):
        run(tmp_path, plan, mode="formal", sid="formal-e4b", root=root, ds=ds, pins=pins, cfg=cfg)


# ---------------------------------------------------------------- analysis

def rows_for(Y: dict, se: float = 5.0) -> list:
    """Y: cell -> (U, M); three restarts at -se, 0, +se around each."""
    out = []
    for cell, (U, M) in Y.items():
        for mix, y in (("uniform", U), ("mixed", M)):
            for r, d in zip((1, 2, 3), (-se, 0.0, se)):
                out.append({"cell": cell, "cond": e4._cond(cell), "mix": mix, "restart": r, "valid": True,
                            "short_class_p95_ttft_ms": y + d, "preemptions": 0,
                            "order": {"short_p95_excl_first_c_ms": (y + d) / 4}})
    return out


B0 = (4260.0, 23200.0)


@pytest.mark.parametrize("P, PT, row", [
    ((4260.0, 6000.0), (4500.0, 5000.0), "R1"),          # the order alone removes most of the penalty
    ((4260.0, 14000.0), (4500.0, 6000.0), "R2"),         # the order removes < 1/2; with T it is M
    ((4260.0, 14000.0), (4500.0, 14000.0), "R3"),        # 20-50 % only
    ((4260.0, 22800.0), (4500.0, 22000.0), "R4"),        # nothing
])
def test_the_reading_table(P, PT, row):
    a = a4.analyze(rows_for({"B0@25": B0, "T@25": (4560.0, 21600.0), "P@25": P, "PT@25": PT}), CFG)
    assert a["gate"]["status"] == "passes" and a["row"]["row"] == row
    assert a["hypotheses"]["H-E4-0"]["verdict"] == "supported"
    assert a["hypotheses"]["H-E4-R"]["verdict"] == "supported"
    assert a["hypotheses"]["H-E4a"]["verdict"] == ("not supported" if row == "R4" else "supported")
    assert a["uniform_specificity"]["ok"] is True
    assert a["burst_free"]["P@25"]["f"] == pytest.approx(1 - math.log(P[1] / P[0]) / math.log(B0[1] / B0[0]))


def test_category_and_effect_details():
    a = a4.analyze(rows_for({"B0@25": B0, "T@25": (4560.0, 21600.0), "P@25": (4260.0, 14000.0),
                             "PT@25": (4500.0, 6000.0)}), CFG)
    vP, vPT = a["versus"]["P@25"], a["versus"]["PT@25"]
    assert vP["category"] == "P" and vP["verdict"] == "E" and vPT["category"] == "M" and vPT["verdict"] == "E"
    assert a["hypotheses"]["H-E4a"]["verdict"] == "supported" and a["hypotheses"]["H-E4b"]["verdict"] == "supported"
    assert a["interaction_policy_x_threshold"]["value"] == pytest.approx(
        (a["cells"]["B0@25"]["rho"] - a["cells"]["P@25"]["rho"]) - (a["cells"]["T@25"]["rho"]
                                                                    - a["cells"]["PT@25"]["rho"]))


def test_gate_failure_and_missing_cells():
    a = a4.analyze(rows_for({"B0@25": (4260.0, 4300.0), "T@25": (4560.0, 4300.0), "P@25": (4260.0, 4300.0),
                             "PT@25": (4500.0, 4300.0)}), CFG)
    assert a["row"]["row"] == "R0" and a["hypotheses"]["H-E4-0"]["verdict"] == "not supported"
    rows = [r for r in rows_for({"B0@25": B0, "T@25": (4560.0, 21600.0), "P@25": (4260.0, 6000.0),
                                 "PT@25": (4500.0, 5000.0)}) if not (r["cell"] == "PT@25" and r["restart"] == 3)]
    a = a4.analyze(rows, CFG)
    assert a["row"]["row"] == "R0c" and a["row"]["incomplete"] is True
    assert a["hypotheses"]["H-E4b"]["verdict"] == "NT"
    a = a4.analyze(rows_for({"B0@25": B0, "T@25": (4560.0, 6000.0), "P@25": (4260.0, 6000.0),
                             "PT@25": (4500.0, 5000.0)}), CFG)
    assert a["row"]["t_note"] and a["hypotheses"]["H-E4-R"]["verdict"] == "not supported"
