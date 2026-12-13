#!/usr/bin/env python3
"""Stage E4 runner (decision 053): one 024 observed boot and one bench per planned boot, under the GPU lock, with
031's idle window and spill guard (run_capacity._Harness) and Advanced's observability (run_adv: the OTLP receiver,
the iteration log, 1 Hz series, scrapes, adv_decomp). The run loop, the row measurements and the validity rules are
E2's (run_stage_e2, frozen; its helpers are imported, not changed), with E4's conditions and two additions:

- the priority manipulation check (053 §3): a P / PT mixed bench runs through bench_priority.py, whose record must name
  exactly the measured requests with a long prompt (bench input_lens >= long_min_tokens) at long_priority and no short
  one; every other boot must leave no record. The server side is checked by its non-default args (scheduling_policy
  'priority' for P / PT, absent for B0 / T); an engine without the priority policy rejects any priority but 0, so a
  bench whose requests all completed was served with it.
- the order description (053 §5, descriptive): from the derived requests (enqueue e = arrival + F, admission
  s = e + Q, first token f = s + P), the long-short pairs in which the short entered the queue while the long was
  still waiting ("waiting pairs") and those in which the short was admitted first ("overtakes"); the short tail's
  (client TTFT >= that run's short P90) mean Q and P; the long share of the prompt tokens prefilled during the tail
  shorts' waits (each request's tokens spread evenly over [s, f]); the short P95 TTFT without the first C requests.

A row is valid by run_stage_e2.invalid_reasons plus the priority check; after an invalid row the rest of that cell and
mix is skipped (024); three boots in a row never ready stop the session; the formal session stops between boots at
the cap. A session.json stub (status running) is written before the first boot and replaced atomically; a formal run
refuses when results/stage_e already holds a valid formal E4 session or two attempts. Plans must be exactly
build_plan's (the smoke's under mini_num_prompts(20)). Smoke mode checks 053 §7 (smoke_checks), then masks the
latencies (run_capacity.mask_smoke and run_stage_e2.mask_smoke_latencies).

Usage (WSL, research checkout):
    flock -n /tmp/ai-portfolio-gpu.lock .venv/bin/python benchmarks/run_stage_e4.py --plan plan.json \\
        --out results/stage_e/<session> --dataset mixed:2048=data/core_b/mixed-2048.jsonl --gpu-lock-held \\
        (--formal | --smoke)
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
import signal
import sys
import time
import tomllib
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "scripts"))
import adv_decomp as ad  # noqa: E402
import core_b_plan as bp  # noqa: E402
import gpu_idle as gi  # noqa: E402
import run_adv as ra  # noqa: E402
import run_capacity as rc  # noqa: E402
import run_stage_e2 as re2  # noqa: E402
import stage_e4_plan as e4p  # noqa: E402
from run_core_a import env_problems, provenance_problems, sha256_json, write_raw_manifest  # noqa: E402

SCHEMA_VERSION = 1
DECOMP_COND = {"B0": "B0", "T": "T", "P": "B0", "PT": "T"}   # adv_decomp's knobs (gate on; T's threshold)
NOT_READY_STOP = re2.NOT_READY_STOP


class RunError(rc.RunError):
    pass


def boot_tag(boot: dict) -> str:
    return f"b{boot['block']}-{boot['cell'].replace('@', '-c')}-{boot['mix']}-r{boot['restart']}"


def record_path(raw: Path, tag: str) -> Path:
    return raw / f"{tag}.priority.json"


def invalid_reasons(row: dict) -> list:
    out = re2.invalid_reasons(row)
    if (row.get("manip") or {}).get("priority_ok") is False:
        out.append("priority manipulation (053 §3)")
    return out


def priority_problems(boot: dict, record, input_lens, *, long_priority: int, min_tokens: int) -> list:
    """053 §3: a wrapper boot's record names exactly the long requests of the bench (in its order) at long_priority
    and no short one; any other boot has no record."""
    if not boot.get("wrapper"):
        return [] if record is None else ["a priority record exists for a boot without priorities"]
    if record is None:
        return ["no priority record from bench_priority.py"]
    if input_lens is None:
        return ["no bench input_lens to check the priority record against"]
    want = [i for i, n in enumerate(input_lens) if n >= min_tokens]
    out = []
    if record.get("n") != len(input_lens) or record.get("n") != boot["N"]:
        out.append(f"priority record n {record.get('n')} != {len(input_lens)} bench requests / N {boot['N']}")
    if record.get("long_indices") != want:
        out.append(f"priority record long_indices {record.get('long_indices')} != the bench's long requests {want}")
    if (record.get("priority"), record.get("min_tokens")) != (long_priority, min_tokens):
        out.append(f"priority record {record.get('priority')} / {record.get('min_tokens')} != {long_priority} / "
                   f"{min_tokens}")
    if record.get("short_with_priority") != 0:
        out.append(f"{record.get('short_with_priority')} short requests carry a priority")
    if not want:
        out.append("the bench has no long request: the manipulation is empty")
    return out


def _pct(values: list, q: float):
    """numpy's default (linear) percentile."""
    v = sorted(values)
    if not v:
        return None
    k = (len(v) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def order_stats(derived: list, *, C: int) -> dict:
    """053 §5 (descriptive): waiting pairs, overtakes, the short tail's mean Q / P, the long share of the prompt tokens
    prefilled during the tail shorts' waits, and the short P95 TTFT without the first C requests."""
    reqs = []
    for r in derived:
        if None in (r.get("arrival"), r.get("F_ms"), r.get("Q_ms"), r.get("P_ms"), r.get("client_ttft_ms")):
            continue
        e = r["arrival"] + r["F_ms"] / 1000
        s = e + r["Q_ms"] / 1000
        reqs.append({**r, "e": e, "s": s, "f": s + r["P_ms"] / 1000})
    shorts = [r for r in reqs if r["cls"] == "short"]
    longs = [r for r in reqs if r["cls"] == "long"]
    pairs = [(lg, sh) for lg in longs for sh in shorts if sh["e"] > lg["e"] and lg["s"] > sh["e"]]
    out = {"n": len(reqs), "waiting_pairs": len(pairs), "overtakes": sum(sh["s"] < lg["s"] for lg, sh in pairs),
           "tail_q_ms": None, "tail_p_ms": None, "tail_long_work_share": None,
           "short_p95_excl_first_c_ms": _pct([r["client_ttft_ms"] for r in shorts if r["idx"] >= C], 95)}
    if not shorts:
        return out
    p90 = _pct([r["client_ttft_ms"] for r in shorts], 90)
    tail = [r for r in shorts if r["client_ttft_ms"] >= p90]
    out["tail_q_ms"] = sum(r["Q_ms"] for r in tail) / len(tail)
    out["tail_p_ms"] = sum(r["P_ms"] for r in tail) / len(tail)
    tok_long = tok_all = 0.0
    for sh in tail:
        for r in reqs:
            if r is sh or r["f"] <= r["s"]:
                continue
            ov = min(sh["s"], r["f"]) - max(sh["e"], r["s"])
            if ov > 0:
                tok = r["prompt_tokens"] * ov / (r["f"] - r["s"])
                tok_all += tok
                tok_long += tok if r["cls"] == "long" else 0.0
    out["tail_long_work_share"] = tok_long / tok_all if tok_all > 0 else None
    return out


class E4Harness(re2.E2Harness):
    def run_boot(self, boot: dict) -> dict:
        tag = boot_tag(boot)
        idle = self.pre_boot(tag)
        self.snap(f"{tag}.before.json")
        sb = self.pins["stage_b"]
        argv, env = e4p.server_argv_for(boot["cond"], self.pins, gdn_prefill_backend=sb["gdn_prefill_backend"],
                                        gpu_memory_utilization=sb["gpu_memory_utilization"], port=e4p.PORT,
                                        vllm_bin=self.vllm_bin, base_env=self.base_env)
        record = self.session["runs"][tag] = {"argv": argv, "env": ra.recorded_server_env(env), "idle": idle}
        row = self._base_row(boot, tag)
        receiver = self.receiver_factory(self.raw / f"{tag}.otlp", self.raw / f"{tag}.spans.jsonl", boot["prefix"])
        receiver.start()
        proc = None
        try:
            proc = self.popen(argv, env, self.raw / f"{tag}.server.log")
            record["server_started"] = True
            ready, detail = self.wait_ready(proc, record)
            row["ready"] = ready
            metrics = self.metrics_text(ready)
            facts, nondefault, manip = e4p.manipulation_problems(rc._read(self.raw / f"{tag}.server.log"),
                                                                 boot["cond"], self.pins)
            expected = self.plan["expected_blocks"][boot["cond"]]
            cache, blocks = ra.blocks_problems(metrics, expected_blocks=expected, block_size=self.plan["block_size"])
            label = re2.e2p.prefix_caching_label(metrics)
            label_ok = label is False                         # every E4 server keeps Core B's prefix caching off
            record.update(log_facts=facts, nondefault=nondefault, cache_config=cache, prefix_caching_label=label)
            row["manip"].update(facts_ok=not manip, blocks_ok=not blocks, pc_label_ok=label_ok,
                                scheduling_policy=(nondefault or {}).get("scheduling_policy", "fcfs"),
                                num_gpu_blocks=(cache or {}).get("num_gpu_blocks"),
                                block_size=(cache or {}).get("block_size"))
            stop = ([] if ready else [f"server not ready{detail}"]) + manip + blocks
            if ready and not label_ok:
                stop.append(f"cache_config_info enable_prefix_caching {label!r}; E4 keeps it off")
            self.check_log(proc, "during the server start")
            if not stop and proc.poll() is not None:
                stop = [f"server exited (code {proc.poll()!r}) before its bench"]
            if not stop:
                entry = self.spill_check("ready", tag)
                if entry["spilled"]:
                    stop = [rc.spill_reason(entry, self.guard) + "; no bench runs on this boot"]
            if stop:
                row["reasons"] = stop
            else:
                self.bench_and_measure(boot, row, record, receiver, cache, proc)
                row["reasons"] += self.spill_row(row)
        finally:
            record["spill"] = self.guard.record() if self.guard else None
            self.teardown(tag, proc, record, receiver)
        self.check_log(proc, "at teardown")
        receiver.raise_if_failed()
        self.snap(f"{tag}.after.json")
        row["invalid_reasons"] = invalid_reasons(row)
        row["valid"] = not row["invalid_reasons"]
        return self.emit(row)

    def bench_and_measure(self, boot: dict, row: dict, record: dict, receiver, cache: dict, proc) -> None:
        tag, cond, mix = row["tag"], boot["cond"], boot["mix"]
        url = f"{self.base}/metrics"
        t_before = self.wall()
        code0, before = self.http_get(url)
        before = before if code0 == 200 else ""
        (self.raw / f"{tag}.metrics.before.txt").write_text(before)
        rec_path = record_path(self.raw, tag)
        argv = e4p.bench_argv_for(self.pins, self.cfg, cond=cond, mix=mix, prefix=boot["prefix"],
                                  result_dir=str(self.raw), result_filename=f"{tag}.bench.json",
                                  datasets=self.datasets, record=str(rec_path), vllm_bin=self.vllm_bin)
        row["argv"] = argv
        sampler = ra.TimeSeriesSampler(self.http_get, url, self.sample_interval, wall=self.wall)
        sampler.start()
        try:
            code, timed_out = self.run_bench(argv, self.raw / f"{tag}.bench.log", {**self.base_env, **bp.bench_env()},
                                             boot["timeout_s"])
        finally:
            samples = sampler.stop()
        self.check_log(proc, "during the bench")
        row["healthy_after_bench"] = self.http_get(f"{self.base}/health")[0] == 200
        code1, after = self.http_get(url)
        after = after if code1 == 200 else ""
        t_after = self.wall()
        record.update(t_before=t_before, t_after=t_after)
        try:
            mem = self.gpu_sample().get("mem_used_mib")
        except Exception as exc:  # noqa: BLE001 - descriptive (run_adv.mem_probe): never costs Y or the session
            row.setdefault("mem_probe_errors", []).append(f"after the bench: {type(exc).__name__}: {exc}")
            mem = None
        idle_mib = (record.get("idle") or {}).get("idle_mib")
        row.update(mem_after_bench_mib=mem,
                   mem_increment_mib=None if mem is None or idle_mib is None else mem - idle_mib)
        (self.raw / f"{tag}.metrics.after.txt").write_text(after)
        ra._write_jsonl(self.raw / f"{tag}.series.jsonl", samples)
        path = self.raw / f"{tag}.bench.json"
        res = json.loads(path.read_text()) if code == 0 and not timed_out and path.is_file() else None
        waited = ra.wait_for_spans(receiver, boot["N"], now=self.now, sleep=self.sleep,
                                   limit_s=self.plan.get("span_wait_s", ra.SPAN_WAIT_S))[1] if res is not None else 0.0
        receiver.raise_if_failed()
        row["spans"] = {**receiver.stats(), "waited_s": round(waited, 1)}
        reasons = []
        if timed_out:
            row["timeout"] = True
            reasons.append(f"timeout: the bench exceeded {boot['timeout_s']} s; its process group was killed")
        elif res is None:
            reasons.append(f"vllm bench serve exit {code}")
        if res is not None:
            fields = ra.bench_fields(res, L=boot["L"], C=boot["C"], mix=mix)
            reasons = fields.pop("reasons") + reasons
            row.update(fields)
            row["result"] = f"raw/{tag}.bench.json"
        pri = e2_read_json(rec_path)
        e = self.cfg["e4"]
        pri_problems = priority_problems(boot, pri, (res or {}).get("input_lens"), long_priority=e["long_priority"],
                                         min_tokens=e["long_min_tokens"]) if (res is not None or pri is not None
                                                                              or not boot.get("wrapper")) else []
        row["priority_record"] = None if pri is None else {k: pri.get(k) for k in ("n", "priority", "min_tokens",
                                                                                    "long_indices",
                                                                                    "short_with_priority")}
        if res is not None or pri is not None:
            row["manip"]["priority_ok"] = not pri_problems
        reasons += pri_problems
        try:
            pre = ad.counter_delta(before, after, ad.PREEMPTIONS)
        except ad.DecompError:
            pre = None
        series = ra.series_summary(samples)
        waiting = [s.get("vllm:num_requests_waiting") for s in samples if s.get("vllm:num_requests_waiting") is not None]
        row.update(preemptions=None if pre is None else int(pre), kv_peak=series["kv_peak"],
                   series=series, one_hz=ad.one_hz_shares(samples, nb=cache["num_gpu_blocks"], L=boot["L"]),
                   beta=(sum(w > 0 for w in waiting) / len(waiting)) if waiting else None,
                   scrape_delta=ra.scrape_deltas(before, after))
        spans = receiver.read_spans() if res is not None else []
        steps = ad.parse_iteration_log(rc._read(self.raw / f"{tag}.server.log").splitlines())
        ra._write_jsonl(self.raw / f"{tag}.steps.jsonl", steps)
        window = ad.steps_in_window(steps, t_before, t_after)
        row["n_steps_window"] = len(window)
        prompt = row["scrape_delta"].get("vllm:prompt_tokens_total")
        row["ctx_tokens_window"] = sum(s["ctx_tok"] for s in window)
        row["recompute_tokens"] = None if prompt is None else row["ctx_tokens_window"] - prompt
        row["budget_full_share"] = re2.budget_full_share(window)
        threshold = self.plan["thresholds"].get(cond)
        if threshold and (window or res is not None):
            chunk = ra.chunk_problems(window, threshold)
            row["manip"]["chunk_ok"] = not chunk
            reasons += chunk
        if res is not None:
            try:
                row["decomp"] = ad.summarize_run(
                    spans=spans, detailed=res, steps=steps, prefix=boot["prefix"], L=boot["L"],
                    cond=DECOMP_COND[cond], num_gpu_blocks=cache["num_gpu_blocks"], metrics_before=before,
                    metrics_after=after, window=(t_before, t_after), block_size=self.plan["block_size"],
                    long_prefill_token_threshold=threshold or self.pins["advanced"]["long_prefill_token_threshold"])
                records = [r for r in ad.llm_request_records(spans)
                           if r.get("arrival") is not None and t_before <= r["arrival"] <= t_after]
                derived = ad.derived_requests(ad.align(records, res, prefix=boot["prefix"], L=boot["L"]))
                ra._write_jsonl(self.derived / f"{tag}-requests.jsonl", derived)
                row["derived"] = f"derived/{tag}-requests.jsonl"
                row["lq_short"] = re2.mean_queued_short(derived, t_before, t_after)
                row["order"] = order_stats(derived, C=boot["C"])
            except Exception as exc:  # noqa: BLE001 - the descriptive layer never costs a measured Y
                row["decomp"] = None
                row["decomp_error"] = f"{type(exc).__name__}: {exc}"
        row["ok"] = bool(res is not None and row.get("ok") and not timed_out)
        row["reasons"] = reasons


def e2_read_json(path: Path):
    return re2.e2p._read_json(path) if Path(path).is_file() else None


def _skipped(boot: dict, why: str) -> dict:
    return {**{k: boot[k] for k in ("block", "cell", "cond", "C", "L", "mix", "restart", "N", "warmup", "prefix",
                                     "timeout_s")},
            "tag": boot_tag(boot), "ok": False, "skipped": True, "valid": False, "reasons": [why], "manip": {}}


def a10_ok(row: dict) -> bool:
    """024 A10 for the smoke: (a), (b), (d) pass; (c) passes or is exempt (preemptions in the window)."""
    d = row.get("decomp")
    if not isinstance(d, dict):
        return False
    c = d.get("checks") or {}
    return all(c.get(k) is True for k in ("a", "b", "d")) and c.get("c") is not False


def smoke_checks(plan: dict, rows: list, session: dict) -> dict:
    """053 §7's pass conditions over the smoke's rows (before the latencies are masked)."""
    by = {(r["cell"], r["mix"]): r for r in rows}
    run = [r for r in rows if not r.get("skipped")]
    policy = {r["tag"]: r["manip"].get("scheduling_policy") for r in run}
    checks = {"covered": sorted(by) == sorted(e4p.SMOKE) and len(rows) == len(e4p.SMOKE),
              "every_boot_valid": all(r["valid"] for r in rows),
              "a10": all(a10_ok(r) for r in run) and len(run) == len(rows),
              "chunk_checks": all(r["manip"].get("chunk_ok") is True for r in rows if r["cond"] in e4p.CHUNKED),
              "priority_records": all(r["manip"].get("priority_ok") is True for r in rows)
              and all(r.get("priority_record") for r in rows if e4p.uses_wrapper(r["cond"], r["mix"])),
              "scheduling_policy": all(policy.get(r["tag"]) == ("priority" if r["cond"] in e4p.PRIORITY else "fcfs")
                                       for r in run) and len(run) == len(rows),
              "blocks": all(r["manip"].get("num_gpu_blocks") == plan["expected_blocks"][r["cond"]]
                            and r["manip"].get("block_size") == plan["block_size"] for r in rows),
              "derived": all(r.get("derived") for r in rows),
              "order_stats": all(isinstance(r.get("order"), dict) for r in rows),
              "no_spill": not any((r.get("spill") or {}).get("spilled") for r in rows),
              "teardown_clean": not session.get("teardown_problems")}
    return {"ok": all(checks.values()), "checks": checks, "covered": sorted([list(k) for k in by]),
            "measured_blocks": {r["cond"]: r["manip"].get("num_gpu_blocks") for r in rows},
            "scheduling_policy": policy,
            "priority_long_indices": {r["tag"]: (r.get("priority_record") or {}).get("long_indices") for r in rows
                                      if e4p.uses_wrapper(r["cond"], r["mix"])}}


def mask_smoke(out: Path, session: dict) -> list:
    """run_capacity.mask_smoke (rows keep counts and flags, derived requests idx / cls / out) and
    run_stage_e2.mask_smoke_latencies (the bench window, startup times, Prometheus, step and series files): smoke
    latencies are not looked at (024)."""
    return rc.mask_smoke(out) + re2.mask_smoke_latencies(out, session)


def run_session(plan: dict, *, pins: dict, cfg: dict, pins_sha256: str, out_dir, session_id: str, mode: str,
                popen: Callable, signal_group: Callable, group_alive: Callable, http_get: Callable,
                run_bench: Callable, gpu_sample: Callable, compute_apps: Callable, shared_usage: Callable,
                lock_held_check: Callable, gpu_lock_held: bool, capture_env: Callable, datasets: dict,
                receiver_factory: Callable, expected_plan: dict | None, vllm_bin: str = ".venv/bin/vllm",
                base_env=None, toolchain_check: Callable = bp.toolchain_problems, sample_interval: float = 1.0,
                now: Callable = time.monotonic, sleep: Callable = time.sleep, wall: Callable = time.time,
                clock: Callable = lambda: dt.datetime.now(dt.timezone.utc).isoformat(), repo_root=ROOT) -> dict:
    base_env = dict(os.environ if base_env is None else base_env)
    if mode not in ("formal", "smoke") or plan.get("stage") != e4p.STAGE or plan.get("mode") != mode:
        raise RunError(f"not an E4 {mode} plan")
    out = Path(out_dir)
    if out.resolve().parent != Path(repo_root).resolve().joinpath(*e4p.RESULTS):
        raise RunError(f"{out_dir} is not results/stage_e/<session id> (053)")
    if not (gpu_lock_held and lock_held_check()):
        raise RunError("E4 boots hold the GPU lock: flock -n /tmp/ai-portfolio-gpu.lock ... --gpu-lock-held "
                       "(verified, not trusted; MACHINE_POLICY)")
    formal = mode == "formal"
    problems = []
    if plan.get("harness_sha256") != e4p.harness_sha256() or expected_plan is None or plan != expected_plan:
        problems.append(f"a {mode} plan must be exactly stage_e4_plan.build_plan's (053 §7)")
    if formal:
        if any(k.startswith("PYTORCH_") for k in base_env):
            problems.append("the caller's env carries PYTORCH_* variables (041 v3 §2.3)")
        inherited = bp.inherited_unlisted(base_env)
        if inherited:
            problems.append(f"inherited engine variables {inherited}: a formal session inherits none (030 8.6)")
        prior = e4p.formal_attempts(repo_root)
        if len(prior) >= 2 or any(a["valid"] for a in prior):
            problems.append(f"formal E4 attempts {[a['dir'].name for a in prior]} already exist: one valid session, "
                            "or one void attempt and its rerun, at most (053 §7)")
    used = sorted({b["dataset"] for b in plan["boots"] if b["dataset"]})
    dataset_sha = {}
    for key in used:
        path = datasets.get(key)
        if not path or not Path(path).is_file():
            problems.append(f"dataset {key} missing (--dataset {key}=<file>)")
            continue
        dataset_sha[key] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        want = plan["datasets_sha256"].get(key)
        if dataset_sha[key] != want:
            problems.append(f"dataset {key} sha256 {dataset_sha[key]} is not the pinned {want}")
    missing = toolchain_check(e4p.ap.server_env_for(re2.e2p.strip_env(base_env), pins))
    if missing:
        problems.append("toolchain incomplete (014): " + "; ".join(missing))
    if problems:
        raise RunError("; ".join(problems))
    if out.exists():
        raise RunError(f"{out} exists; sessions are never resumed or overwritten")
    for sub in ("raw", "env", "derived"):
        (out / sub).mkdir(parents=True)
    session = {"schema_version": SCHEMA_VERSION, "session_id": session_id, "stage": e4p.STAGE, "mode": mode,
               "formal": formal, "status": "running", "plan_sha256": sha256_json(plan), "pins_sha256": pins_sha256,
               "stage_e4_sha256": plan["stage_e4_sha256"], "harness_sha256": e4p.harness_sha256(),
               "datasets_sha256": dataset_sha, "gpu_idle": gi.criterion(pins["stage_b"]["v_total_mib"]),
               "started_at": clock(), "boots": [], "runs": {}}

    def write_session():                                    # atomic: a torn write never hides the attempt
        tmp = out / "session.json.tmp"
        tmp.write_text(json.dumps(session, indent=1) + "\n")
        os.replace(tmp, out / "session.json")

    write_session()
    try:
        (out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
        pre = capture_env(out_path=out / "env" / "preflight.json", gpu_lock_held=True)
        session["host"] = {"system": (pre.get("os") or {}).get("system"), "wsl": (pre.get("os") or {}).get("wsl"),
                           "nvidia": bool((pre.get("gpu") or {}).get("nvidia"))}
        got = ((pre.get("runtime") or {}).get("vllm") or {}).get("vllm")
        session["vllm_version"] = got
        bad = [] if got == pins["vllm"]["version"] else [f"vLLM {got!r}, not the pinned {pins['vllm']['version']}"]
        if formal:
            bad += env_problems(pre, "wsl2-cuda") + provenance_problems(pre, pre) + re2.e2p.host_problems(
                session["host"])
        if bad:
            session["refused"] = bad
            raise RunError(f"{mode} E4 session refused before it starts: " + "; ".join(bad))
        fh = open(out / "rows.jsonl", "w")
        h = E4Harness(plan={**plan, "server_ready_timeout_s": plan.get("server_ready_timeout_s", ra.STARTUP_TIMEOUT_S)},
                      pins=pins, out=out, session=session, formal=formal, pre=pre, rows_fh=fh, popen=popen,
                      signal_group=signal_group, group_alive=group_alive, http_get=http_get, run_bench=run_bench,
                      gpu_sample=gpu_sample, compute_apps=compute_apps, shared_usage=shared_usage,
                      lock_held_check=lock_held_check, capture_env=capture_env,
                      base_env=re2.e2p.strip_env(base_env), vllm_bin=vllm_bin, sample_interval=sample_interval,
                      now=now, sleep=sleep, clock=clock, cfg=cfg, datasets=datasets,
                      receiver_factory=receiver_factory, wall=wall)
        invalid_cells, t0, not_ready = {}, now(), 0
        ctx = rc.mini_num_prompts(e4p.SMOKE_N) if mode == "smoke" else contextlib.nullcontext()
    except BaseException as exc:
        session["status"] = "refused"
        if "refused" not in session:
            session["aborted"] = f"{type(exc).__name__}: {exc}"
        write_session()
        raise
    rows = []
    with fh:
        try:
            with ctx:
                for boot in plan["boots"]:
                    cell = (boot["cell"], boot["mix"])
                    if session.get("stopped"):
                        rows.append(h.emit(_skipped(boot, session["stopped"])))
                    elif plan.get("cap_s") and now() - t0 > plan["cap_s"]:
                        session["cap_reached"] = True
                        rows.append(h.emit(_skipped(boot, f"time cap {plan['cap_s']:.0f} s reached (053 §7)")))
                    elif cell in invalid_cells:
                        rows.append(h.emit(_skipped(boot, f"cell {cell} had an invalid run ({invalid_cells[cell]}; "
                                                          "024)")))
                    else:
                        row = h.run_boot(boot)
                        rows.append(row)
                        if not row["valid"]:
                            invalid_cells[cell] = row["tag"]
                        not_ready = 0 if row.get("ready") else not_ready + 1
                        if not_ready >= NOT_READY_STOP:
                            session["stopped"] = f"{NOT_READY_STOP} boots in a row never ready (041 v3 §2.9)"
        except BaseException as exc:
            session["aborted"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            started = any(r.get("server_started") for r in session["runs"].values())
            status = "finished" if "aborted" not in session else "aborted" if started else "refused"
            session.update({"status": status, "finished_at": clock(),
                            "env_flags": h.env_flags, "env_valid": not h.env_flags,
                            "outcomes": {"boots": len(rows), "valid": sum(r["valid"] for r in rows),
                                         "skipped": sum(bool(r.get("skipped")) for r in rows)}})
            if mode == "smoke":
                session["smoke"] = smoke_checks(plan, rows, session) if "aborted" not in session else \
                    {"ok": False, "aborted": session["aborted"]}
                (out / "smoke.json").write_text(json.dumps(session["smoke"], indent=1) + "\n")
                mask_smoke(out, session)
            session["rows_sha256"] = hashlib.sha256((out / "rows.jsonl").read_bytes()).hexdigest()
            write_raw_manifest(out)
            write_session()
    return session


def main(argv: list | None = None) -> int:  # pragma: no cover - thin CLI, WSL only
    import coreb_smoke as smoke
    import run_core_b as rb
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dataset", action="append", default=[], help="mixed:2048=path")
    parser.add_argument("--vllm-bin", default=".venv/bin/vllm")
    parser.add_argument("--gpu-lock-held", action="store_true")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--formal", dest="mode", action="store_const", const="formal")
    modes.add_argument("--smoke", dest="mode", action="store_const", const="smoke")
    args = parser.parse_args(argv)
    raw = (ROOT / "configs" / "pins.toml").read_bytes()
    pins, cfg = tomllib.loads(raw.decode()), tomllib.loads(e4p.CONFIG.read_text())
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, smoke._exit_on_signal)
    plan = json.loads(Path(args.plan).read_text())
    pins_sha = hashlib.sha256(raw).hexdigest()
    try:
        expected = e4p.build_plan(pins, cfg, mode="formal", pins_sha256=pins_sha) if args.mode == "formal" else \
            e4p.smoke_plan(pins, cfg, pins_sha256=pins_sha)
        s = run_session(plan, pins=pins, cfg=cfg, pins_sha256=pins_sha, out_dir=args.out,
                        session_id=Path(args.out).name, mode=args.mode, popen=ra.start_server,
                        signal_group=smoke.signal_group, group_alive=smoke.group_alive, http_get=rb.default_http_get,
                        run_bench=ra.default_run_bench, gpu_sample=gi.nvidia_sample,
                        compute_apps=rc.compute_apps_bounded, shared_usage=gi.read_shared_usage,
                        lock_held_check=ra.held_gpu_lock, gpu_lock_held=args.gpu_lock_held,
                        capture_env=rb.make_vllm_env_capture(ROOT / "scripts" / "env_capture.py"),
                        datasets=dict(x.split("=", 1) for x in args.dataset),
                        receiver_factory=ra.receiver_factory_for(pins), vllm_bin=args.vllm_bin,
                        expected_plan=expected)
    except (RunError, rc.RunError, ra.RunError, e4p.PlanError) as exc:
        print(f"run_stage_e4: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"outcomes": s["outcomes"], "smoke": (s.get("smoke") or {}).get("ok"),
                      "stopped": s.get("stopped")}))
    return 0 if args.mode == "formal" or (s.get("smoke") or {}).get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
