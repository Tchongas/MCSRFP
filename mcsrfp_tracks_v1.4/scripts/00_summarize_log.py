#!/usr/bin/env python
"""Summarize data/tracks/build_log.jsonl into a compact gate report (G2 to G6, plus yaw jumps).

The log contains no UUIDs, so the output is safe to paste. Pass criteria are the
provisional ones from SPEC.md section 3. Logs written by older builder versions are still
readable (missing fields print as '-').

    python scripts/00_summarize_log.py [path/to/build_log.jsonl]
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BAD_WARNINGS = {"pitch_out_of_range", "many_fast_steps", "implausible_speed"}  # last one: logs from builder < 0.2
ALIGN_MAX_ERR = 3.0  # blocks, provisional (SPEC G3)
ALIGN_MIN_FRAC = 0.9  # fraction of runs that must be aligned at shift 0
TIE_MS = 1000  # an out-of-order phase pair closer than this is treated as simultaneous


def fmt(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def fast_count(v):
    return v.get("n_fast_steps", v.get("implausible_speed_ticks"))


def main(path: Path | None = None) -> None:
    path = path if path is not None else ROOT / "data" / "tracks" / "build_log.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"log: {path}  ({len(rows)} lines)")
    versions = Counter(r.get("builder_version", "old") for r in rows if r["status"] == "ok")
    print("builder versions:", dict(versions), "\n")

    status = Counter(r["status"] for r in rows)
    print("G6 coverage:", dict(status))
    for r in rows:
        if r["status"] not in ("ok", "exists"):
            print("   ", r["status"], r.get("file"), "-", r.get("reason", "")[:160])
    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        print("\nNo ok runs to summarize.")
        return

    print("\nper run: id, minutes, camera-updated frac, pitch range | max speed b/tick, fast steps | "
          "dyaw max: all / away from discont / far (+-3 ticks), n>=90 far | timeline: events, err@0, order violations")
    details: list[str] = []
    for r in ok:
        v, t = r["validation"], r.get("timeline", {})
        a = t.get("alignment") or {}
        rid = r["run_id"][:8]
        print(
            f"  {rid} {fmt(v.get('minutes'),1):>4}min look={fmt(v.get('look_updated_frac'))} "
            f"pitch=[{fmt(v.get('pitch_min'),0)},{fmt(v.get('pitch_max'),0)}] | "
            f"v={fmt(v.get('max_speed_blocks_per_tick'),1)} fast={fast_count(v)} | "
            f"dyaw={fmt(v.get('max_abs_dyaw_deg'),0)}/{fmt(v.get('max_abs_dyaw_nondiscont_deg'),0)}/"
            f"{fmt(v.get('max_abs_dyaw_far_deg'),0)} n90={v.get('n_dyaw_ge90_far', v.get('n_dyaw_ge90_nondiscont'))} | "
            f"tl={t.get('n_timeline_events')} err0={fmt(a.get('median_err_at_0'),1)} mono={t.get('monotone_violations')}"
        )
        for ex in v.get("fast_step_examples", v.get("implausible_examples", [])):
            details.append(f"  {rid} fast step: {json.dumps(ex)}")
        for ex in v.get("big_yaw_examples", []):
            details.append(f"  {rid} yaw jump far from teleports: {json.dumps(ex)}")
        if t.get("monotone_details"):
            details.append(f"  {rid} phase order: {t['monotone_details']}")
        if a.get("median_err_at_0") is not None and a["median_err_at_0"] > ALIGN_MAX_ERR:
            details.append(f"  {rid} alignment: err@0={a['median_err_at_0']} best shift {a.get('best_shift')} "
                           f"gives {a.get('median_err_best')} (n={a.get('n_events')})")
    if details:
        print("\ndetails:")
        print("\n".join(details))

    print("\n--- gates ---")
    bad = [r for r in ok if BAD_WARNINGS & set(r["validation"].get("warnings", []))]
    fc = [fast_count(r["validation"]) or 0 for r in ok]
    print(f"G2 pose plausibility: {len(ok) - len(bad)}/{len(ok)} runs without pitch/fast-step warnings; "
          f"fast steps per run: median {statistics.median(fc)}, max {max(fc)}, runs with any = {sum(1 for c in fc if c)}",
          "-> PASS" if not bad else "-> CHECK")
    pitch_bad = [r for r in ok if "pitch_out_of_range" in r["validation"].get("warnings", [])]
    print(f"   pitch out of range in {len(pitch_bad)}/{len(ok)} runs (nonzero would mean the angle mode is wrong)")

    far = [r["validation"].get("n_dyaw_ge90_far") for r in ok]
    if any(x is not None for x in far):
        far = [x or 0 for x in far]
        print(f"Y1 yaw jumps >= 90 deg far from teleports: {sum(1 for x in far if x)}/{len(ok)} runs, total {sum(far)}",
              "-> explained by teleports" if not sum(far) else "-> NOT explained (see examples; check whether they are real flicks)")
    else:
        print("Y1 yaw jumps far from teleports: not in this log (rebuild with builder >= 0.2).")

    with_tl = [r for r in ok if r.get("timeline", {}).get("n_timeline_events")]
    print(f"   runs with timeline events: {len(with_tl)}/{len(ok)}")
    aligns = [r["timeline"]["alignment"] for r in with_tl if (r["timeline"].get("alignment") or {}).get("median_err_at_0") is not None]
    if aligns:
        errs0 = [a["median_err_at_0"] for a in aligns]
        aligned = sum(1 for e in errs0 if e <= ALIGN_MAX_ERR)
        ok3 = aligned / len(aligns) >= ALIGN_MIN_FRAC
        print(f"G3 timeline alignment: {aligned}/{len(aligns)} runs have median error <= {ALIGN_MAX_ERR} blocks at shift 0 "
              f"(median {statistics.median(errs0):.2f}, max {max(errs0):.1f})", "-> PASS" if ok3 else "-> CHECK")
        if not ok3:
            print("   If one nonzero shift dominates with a much lower error, rebuild with --phase-offset <shift> --overwrite;"
                  " if shifts vary per run, the timeline clock drifts.")
    else:
        print("G3 timeline alignment: not enough events to estimate (need >= 3 per run).")

    dims: dict[str, Counter] = defaultdict(Counter)
    odd: list[str] = []
    for r in with_tl:
        for dim, info in (r["timeline"].get("world_ids") or {}).items():
            dims[dim][info["world"] if info.get("world") is not None else "tie"] += 1
            if info.get("minority") or info.get("tie"):
                odd.append(f"  {r['run_id'][:8]} {dim}: votes={info.get('votes')} minority events={info.get('minority')}")
    for dim, c in dims.items():
        print(f"G4 world id for {dim}: {dict(c)}", "-> consistent" if len(c) == 1 else "-> INCONSISTENT")
    if not dims:
        print("G4 world ids: no data")
    if odd:
        print("   runs where an event disagreed with the majority world:")
        print("\n".join(odd[:15]))

    mono = [(r["run_id"][:8], r["timeline"].get("monotone_details") or []) for r in with_tl
            if r["timeline"].get("monotone_violations")]
    serious = [(rid, d) for rid, ds in mono for d in ds if len(d) < 3 or d[2] > TIE_MS]
    print(f"G5 timeline order: runs with out-of-order pairs = {len(mono)}/{len(with_tl)}; "
          f"pairs more than {TIE_MS} ms apart = {len(serious)}",
          "-> PASS" if not serious else "-> CHECK (a real ordering such as fortress before bastion)")
    for rid, d in serious[:10]:
        print(f"   {rid}: {d}")

    q = sum(1 for r in ok if r.get("quit"))
    mins = [r["validation"]["minutes"] for r in ok]
    print(f"\ninfo: {q} runs ended by a quit pause; minutes min/median/max = "
          f"{min(mins):.1f}/{statistics.median(mins):.1f}/{max(mins):.1f}")
    regs = [r.get("tick_regressions") or 0 for r in ok]
    maxr = [r.get("max_regression_ticks") for r in ok if r.get("max_regression_ticks") is not None]
    print(f"info: tick regressions per run: median {statistics.median(regs)}, max {max(regs)}"
          + (f"; largest regression = {max(maxr)} ticks" if maxr else " (size not logged by this builder version)"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('log', type=Path, nargs='?')
    parser.add_argument('--output', type=Path, help='save the complete report instead of printing it')
    args = parser.parse_args()
    if args.output is None:
        main(args.log)
    else:
        if args.output.suffix.lower() == '.rrf':
            parser.error('Report output must not be a replay')
        try:
            with args.output.open('x', encoding='utf-8') as output:
                with redirect_stdout(output):
                    main(args.log)
        except FileExistsError:
            parser.error('Report output already exists; choose a new filename')
        print(f'Full summary saved to {args.output}')
