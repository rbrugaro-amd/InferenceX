#!/usr/bin/env python3
"""
visualize_atom_logs.py — Atom server-log visualizer.

Sibling of visualize_sglang_logs.py for Atom logs that were started with
enable_log_stats (the default in these runs). Atom does not emit SGLang's
per-step "Decode batch" lines. It emits a ~10s engine summary instead:

  [atom HH:MM:SS] Engine 000: Avg prompt throughput: 1689.1 tokens/s,
    Avg generation throughput: 624.8 tokens/s, Running: 29 reqs,
    Waiting: 0 reqs, GPU KV cache usage: 96.6%, Prefix cache hit rate: 99.1%

That line carries the same headline series (gen throughput, running requests,
KV usage, queue depth, cache hit rate). Extra Atom lines fill in the panels
SGLang gets from prefill batches, retractions, and the prefill delayer:

  Scheduled prefill batch: N reqs, N new tokens
  [Cache Pool] used N (N%), ... evicted this interval N (total N)
  [Pool Pressure] ... state: N/N used
  [Cache Stats Interval] Hit / Compressed-hit / Lost-to-checkpoint
  [PrefillDelayer stats] hold_rate=... fire_*=...
  [MTP Stats Interval] Average toks/fwd — speculative acceptance length

Panels that need data Atom does not log (per-request ReqTimeStats, per-DP
rank breakdowns, Mamba usage) are replaced by the closest Atom series
(instantaneous TPOT, one series per Engine id, state-pool usage) and omitted
with a note when that series is absent.

Timestamps are `[atom HH:MM:SS]` with no date. A backward jump of more than
an hour is treated as a midnight wrap.

USAGE
  Single run:
    python3 utils/visualize_atom_logs.py logs/<run>/server/atom.log -o <run>_dashboard.png

  Overlay:
    python3 utils/visualize_atom_logs.py a/atom.log b/atom.log -l A B -o overlay.png
"""

import argparse
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RUN_COLORS = ["#00D9FF", "#FF6B6B", "#4ECB71", "#FFD93D", "#A78BFA", "#F472B6"]
RANK_COLORS = [
    "#00D9FF", "#FF6B6B", "#4ECB71", "#FFD93D",
    "#A78BFA", "#F472B6", "#FB923C", "#38BDF8",
]

# Engine summaries land about every 10s, so a short window is ~1 minute.
SMOOTH_WINDOW = 5
# Overlay series are one line per run, so a short rolling mean keeps the
# trend readable across a multi-hour log.
OVERLAY_SMOOTH_MIN = 3.0
PREFILL_BIN_SECONDS = 10.0
TPOT_TARGET_MS = 80.0

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
TS_RE = re.compile(r"\[atom(?:\.[^\]]+)? (\d{2}:\d{2}:\d{2})\]")

ENGINE_RE = re.compile(
    r"Engine (\d+): "
    r"Avg prompt throughput: ([\d.]+) tokens/s, "
    r"Avg generation throughput: ([\d.]+) tokens/s, "
    r"Running: (\d+) reqs, Waiting: (\d+) reqs, "
    r"GPU KV cache usage: ([\d.]+)%, "
    r"Prefix cache hit rate: ([\d.]+)%"
)
PREFILL_RE = re.compile(
    r"Scheduled prefill batch: (\d+) reqs, (\d+) new tokens"
)
CACHE_POOL_RE = re.compile(
    r"\[Cache Pool\s*\] used (\d+) \((\d+)%\).*?"
    r"evicted this interval (\d+) \(total (\d+)\)"
)
POOL_PRESSURE_RE = re.compile(
    r"\[Pool Pressure\] paged: (\d+)/(\d+) used.*?state: (\d+)/(\d+) used"
)
CACHE_INTERVAL_RE = re.compile(
    r"\[Cache Stats Interval\] Reqs: (\d+), Cached/Reusable: (\d+)/(\d+), "
    r"Hit: ([\d.]+)%, Compressed-hit: ([\d.]+)%, "
    r"Lost-to-checkpoint: ([\d.]+)%, Lost-unrecoverable: ([\d.]+)%, "
    r"Unreachable: ([\d.]+)%"
)
DELAYER_RE = re.compile(
    r"\[PrefillDelayer stats\] (.+?) \(hold_rate=([\d.]+)%\)"
)
DELAYER_KV_RE = re.compile(r"(\w+)=(\d+)")
# Interval AL is the per-window average. The sibling line with trailing
# spaces ("[MTP Stats         ]") is the cumulative average since startup.
MTP_INTERVAL_RE = re.compile(
    r"\[MTP Stats Interval\] Average toks/fwd: ([\d.]+)"
)
MTP_CUMULATIVE_RE = re.compile(
    r"\[MTP Stats\s+\] Average toks/fwd: ([\d.]+)"
)


class Clock:
    """Turn HH:MM:SS log stamps into datetimes, rolling the day on a wrap."""

    def __init__(self):
        self._day = 0
        self._prev: Optional[datetime] = None

    def parse(self, hms: str) -> datetime:
        t = datetime.strptime(hms, "%H:%M:%S") + timedelta(days=self._day)
        if self._prev is not None and t < self._prev - timedelta(hours=1):
            self._day += 1
            t += timedelta(days=1)
        if self._prev is None or t > self._prev:
            self._prev = t
        return t


def _empty_engine() -> Dict:
    return {
        "ts": [], "prompt": [], "gen": [], "running": [],
        "waiting": [], "kv": [], "hit": [],
    }


def parse_log_file(log_path: str) -> Dict:
    clock = Clock()
    engines: Dict[int, Dict] = {}
    prefill = {"ts": [], "reqs": [], "new_tokens": []}
    cache_pool = {"ts": [], "used_pct": [], "evicted_total": []}
    state_pool = {"ts": [], "used_pct": [], "paged_blocks": [], "paged_cap": []}
    cache_interval = {
        "ts": [], "hit": [], "compressed_hit": [],
        "lost_checkpoint": [], "lost_unrecoverable": [], "unreachable": [],
    }
    delayer = {"ts": [], "hold_rate": [], "counts": {}}  # counts[name] aligned to ts
    mtp = {"interval_ts": [], "interval_al": [], "cumulative_ts": [], "cumulative_al": []}

    def engine(eid: int) -> Dict:
        return engines.setdefault(eid, _empty_engine())

    with open(log_path, "r", errors="replace") as f:
        for raw in f:
            line = ANSI_RE.sub("", raw).replace("\r", "")
            ts_m = TS_RE.search(line)
            if ts_m is None:
                continue
            ts = clock.parse(ts_m.group(1))

            m = ENGINE_RE.search(line)
            if m:
                e = engine(int(m.group(1)))
                e["ts"].append(ts)
                e["prompt"].append(float(m.group(2)))
                e["gen"].append(float(m.group(3)))
                e["running"].append(int(m.group(4)))
                e["waiting"].append(int(m.group(5)))
                e["kv"].append(float(m.group(6)))
                e["hit"].append(float(m.group(7)))
                continue

            m = PREFILL_RE.search(line)
            if m:
                prefill["ts"].append(ts)
                prefill["reqs"].append(int(m.group(1)))
                prefill["new_tokens"].append(int(m.group(2)))
                continue

            m = CACHE_POOL_RE.search(line)
            if m:
                cache_pool["ts"].append(ts)
                cache_pool["used_pct"].append(float(m.group(2)))
                cache_pool["evicted_total"].append(int(m.group(4)))
                continue

            m = POOL_PRESSURE_RE.search(line)
            if m:
                state_used = int(m.group(3))
                state_cap = int(m.group(4))
                state_pool["ts"].append(ts)
                state_pool["used_pct"].append(
                    100.0 * state_used / state_cap if state_cap else float("nan")
                )
                state_pool["paged_blocks"].append(int(m.group(1)))
                state_pool["paged_cap"].append(int(m.group(2)))
                continue

            m = CACHE_INTERVAL_RE.search(line)
            if m:
                cache_interval["ts"].append(ts)
                cache_interval["hit"].append(float(m.group(4)))
                cache_interval["compressed_hit"].append(float(m.group(5)))
                cache_interval["lost_checkpoint"].append(float(m.group(6)))
                cache_interval["lost_unrecoverable"].append(float(m.group(7)))
                cache_interval["unreachable"].append(float(m.group(8)))
                continue

            m = MTP_INTERVAL_RE.search(line)
            if m:
                mtp["interval_ts"].append(ts)
                mtp["interval_al"].append(float(m.group(1)))
                continue

            m = MTP_CUMULATIVE_RE.search(line)
            if m:
                mtp["cumulative_ts"].append(ts)
                mtp["cumulative_al"].append(float(m.group(1)))
                continue

            m = DELAYER_RE.search(line)
            if m:
                sample = {name: int(value) for name, value in DELAYER_KV_RE.findall(m.group(1))}
                delayer["ts"].append(ts)
                delayer["hold_rate"].append(float(m.group(2)))
                for name in set(delayer["counts"]) | set(sample):
                    prev = delayer["counts"].get(name)
                    if prev is None:
                        prev = [0] * (len(delayer["ts"]) - 1)
                        delayer["counts"][name] = prev
                    prev.append(sample.get(name, prev[-1] if prev else 0))
                continue

    return {
        "path": log_path,
        "engine": engines,
        "prefill": prefill,
        "cache_pool": cache_pool,
        "state_pool": state_pool,
        "cache_interval": cache_interval,
        "delayer": delayer,
        "mtp": mtp,
    }


def _elapsed_min(ts_list: List[datetime], t0: datetime) -> List[float]:
    return [(t - t0).total_seconds() / 60.0 for t in ts_list]


def _all_times(data: Dict) -> List[datetime]:
    times = []
    for e in data["engine"].values():
        times.extend(e["ts"])
    for key in ("prefill", "cache_pool", "state_pool", "cache_interval", "delayer"):
        times.extend(data[key]["ts"])
    times.extend(data["mtp"]["interval_ts"])
    times.extend(data["mtp"]["cumulative_ts"])
    return times


def _start_time(data: Dict) -> Optional[datetime]:
    times = _all_times(data)
    return min(times) if times else None


def _end_time(data: Dict) -> Optional[datetime]:
    times = _all_times(data)
    return max(times) if times else None


def smooth_by_minutes(elapsed_min, values, window_min: float = OVERLAY_SMOOTH_MIN) -> np.ndarray:
    """Centered rolling mean over a fixed elapsed-time window."""
    x = np.asarray(elapsed_min, dtype=float)
    y = np.asarray(values, dtype=float)
    if y.size == 0 or window_min <= 0:
        return y
    half = window_min / 2.0
    out = np.empty_like(y)
    for i, t in enumerate(x):
        sel = (x >= t - half) & (x <= t + half)
        out[i] = float(np.mean(y[sel])) if np.any(sel) else y[i]
    return out


def smooth_data(data: List[float], window_size: int = SMOOTH_WINDOW) -> np.ndarray:
    values = np.asarray(data, dtype=float)
    if values.size == 0 or window_size <= 1 or values.size < window_size:
        return values
    kernel = np.ones(window_size) / window_size
    pad = window_size // 2
    padded = np.pad(values, (pad, window_size - 1 - pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _positive_deltas(values: List[int]) -> List[int]:
    if len(values) < 2:
        return []
    return [max(0, b - a) for a, b in zip(values, values[1:])]


def compute_derived(data: Dict) -> Dict:
    t0 = _start_time(data)
    tend = _end_time(data)
    engines = sorted(data["engine"])
    primary = engines[0] if engines else None
    derived = {
        "t0": t0,
        "tend": tend,
        "primary": primary,
        "engines": engines,
        "duration_min": None,
        "mean_gen": None,
        "mean_gen_running": None,
        "mean_gen_waiting": None,
        "max_waiting": None,
        "waiting_samples": 0,
        "last_waiting_min": None,
        "idle_after_min": None,
        "mean_kv": None,
        "max_kv": None,
        "final_hit": None,
        "evicted_total": 0,
        "paged_cap": None,
        "tpot_p50": None,
        "tpot_p99": None,
    }
    if t0 is None or tend is None:
        return derived
    derived["duration_min"] = (tend - t0).total_seconds() / 60.0

    if primary is None:
        return derived
    e = data["engine"][primary]
    if not e["gen"]:
        return derived

    derived["mean_gen"] = float(np.mean(e["gen"]))
    running_gen = [g for g, r in zip(e["gen"], e["running"]) if r > 0]
    waiting_gen = [g for g, w in zip(e["gen"], e["waiting"]) if w > 0]
    if running_gen:
        derived["mean_gen_running"] = float(np.mean(running_gen))
    if waiting_gen:
        derived["mean_gen_waiting"] = float(np.mean(waiting_gen))
    derived["max_waiting"] = int(max(e["waiting"])) if e["waiting"] else 0
    derived["waiting_samples"] = sum(1 for w in e["waiting"] if w > 0)
    derived["mean_kv"] = float(np.mean(e["kv"])) if e["kv"] else None
    derived["max_kv"] = float(max(e["kv"])) if e["kv"] else None
    derived["final_hit"] = float(e["hit"][-1]) if e["hit"] else None

    last_wait = None
    for t, w in zip(e["ts"], e["waiting"]):
        if w > 0:
            last_wait = t
    if last_wait is not None and e["waiting"][-1] == 0:
        derived["last_waiting_min"] = (last_wait - t0).total_seconds() / 60.0
        derived["idle_after_min"] = (tend - last_wait).total_seconds() / 60.0

    if data["cache_pool"]["evicted_total"]:
        derived["evicted_total"] = int(data["cache_pool"]["evicted_total"][-1])
    if data["state_pool"]["paged_cap"]:
        derived["paged_cap"] = int(data["state_pool"]["paged_cap"][-1])

    tpots = [
        r / g * 1000.0
        for r, g in zip(e["running"], e["gen"])
        if g > 0 and r > 0
    ]
    if tpots:
        derived["tpot_p50"] = float(np.percentile(tpots, 50))
        derived["tpot_p99"] = float(np.percentile(tpots, 99))
    return derived


def _bin_prefill(prefill: Dict, t0: datetime) -> Tuple[List[float], List[float], List[float]]:
    if not prefill["ts"]:
        return [], [], []
    width = PREFILL_BIN_SECONDS
    acc: Dict[int, List[int]] = {}
    for t, reqs, tokens in zip(prefill["ts"], prefill["reqs"], prefill["new_tokens"]):
        bucket = int((t - t0).total_seconds() // width)
        slot = acc.setdefault(bucket, [0, 0])
        slot[0] += reqs
        slot[1] += tokens
    keys = sorted(acc)
    elapsed = [(k * width + width / 2.0) / 60.0 for k in keys]
    req_rate = [acc[k][0] / width for k in keys]
    tok_rate = [acc[k][1] / width for k in keys]
    return elapsed, req_rate, tok_rate


def _inst_tpot(engine: Dict) -> Tuple[List[datetime], List[float]]:
    out_ts, out_tpot = [], []
    for t, running, gen in zip(engine["ts"], engine["running"], engine["gen"]):
        if gen > 0 and running > 0:
            out_ts.append(t)
            out_tpot.append(running / gen * 1000.0)
    return out_ts, out_tpot


def _style_ax(ax):
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_ylim(bottom=0)


def plot_single(data: Dict, derived: Dict, output_path: Optional[str], label: str):
    plt.style.use("dark_background")
    t0 = derived["t0"]
    if t0 is None or derived["primary"] is None:
        print(f"WARNING: no parseable engine stats in {data['path']}.")
        return

    n_panels = 9
    fig, axes = plt.subplots(n_panels, 1, figsize=(15, 3.1 * n_panels), sharex=True)
    primary = derived["primary"]
    eng = data["engine"][primary]

    title_bits = [f"Atom metrics — {label}"]
    if derived["duration_min"] is not None:
        title_bits.append(f"{derived['duration_min']:.1f} min")
    if derived["mean_gen"] is not None:
        title_bits.append(f"gen avg {derived['mean_gen']:.0f} tok/s")
    if derived["max_kv"] is not None:
        title_bits.append(f"KV max {derived['max_kv']:.0f}%")
    title_bits.append(f"evictions {derived['evicted_total']}")
    fig.suptitle("  |  ".join(title_bits), fontsize=14, fontweight="bold")

    # --- 1. Prompt + generation throughput ---
    ax = axes[0]
    em = _elapsed_min(eng["ts"], t0)
    ax.plot(em, eng["gen"], color="#00D9FF", linewidth=1.0, alpha=0.35, label="gen throughput")
    ax.plot(em, smooth_data(eng["gen"]), color="#FFD93D", linewidth=1.8,
            label=f"gen smoothed (win={SMOOTH_WINDOW})")
    ax.set_ylabel("Gen throughput\n(tokens/s)", fontsize=10, fontweight="bold")
    _style_ax(ax)
    ax_p = ax.twinx()
    ax_p.plot(em, eng["prompt"], color="#F472B6", linewidth=1.0, alpha=0.25)
    ax_p.plot(em, smooth_data(eng["prompt"]), color="#F472B6", linewidth=1.4,
              label="prompt smoothed")
    ax_p.set_ylabel("Prompt throughput\n(tokens/s)", fontsize=10, fontweight="bold",
                    color="#F472B6")
    ax_p.tick_params(axis="y", colors="#F472B6")
    ax_p.set_ylim(bottom=0)
    handles, labels = ax.get_legend_handles_labels()
    handles_p, labels_p = ax_p.get_legend_handles_labels()
    ax.legend(handles + handles_p, labels + labels_p, loc="lower left",
              fontsize=8, framealpha=0.75)

    # --- 2. Running requests (+ cumulative KV evictions) ---
    ax = axes[1]
    for eid in derived["engines"]:
        e = data["engine"][eid]
        color = RANK_COLORS[eid % len(RANK_COLORS)]
        ax.plot(_elapsed_min(e["ts"], t0), e["running"], color=color,
                linewidth=1.2, alpha=0.9, label=f"engine {eid}")
    ax.set_ylabel("Running requests", fontsize=10, fontweight="bold")
    _style_ax(ax)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.75)
    ax_ev = ax.twinx()
    if data["cache_pool"]["ts"] and derived["evicted_total"] > 0:
        ax_ev.plot(
            _elapsed_min(data["cache_pool"]["ts"], t0),
            data["cache_pool"]["evicted_total"],
            color="#FFFFFF", linewidth=1.5,
            label=f"cumulative KV evictions (total={derived['evicted_total']})",
        )
        ax_ev.legend(loc="lower right", fontsize=8)
    ax_ev.set_ylabel("KV evictions\n(cumulative)", fontsize=9, fontweight="bold",
                     color="#DDDDDD")
    ax_ev.tick_params(axis="y", colors="#DDDDDD")
    ax_ev.set_ylim(bottom=0)

    # --- 3. GPU KV usage (+ state-pool usage) ---
    ax = axes[2]
    for eid in derived["engines"]:
        e = data["engine"][eid]
        color = RANK_COLORS[eid % len(RANK_COLORS)]
        ax.plot(_elapsed_min(e["ts"], t0), e["kv"], color=color,
                linewidth=1.2, alpha=0.9, label=f"engine {eid} GPU KV")
    if data["cache_pool"]["ts"]:
        ax.plot(
            _elapsed_min(data["cache_pool"]["ts"], t0),
            data["cache_pool"]["used_pct"],
            color="#FFFFFF", linewidth=1.0, linestyle=":", alpha=0.7,
            label="paged pool used",
        )
    ax.axhline(y=90, color="yellow", linestyle="--", linewidth=1, alpha=0.5, label="90%")
    ax.set_ylabel("GPU KV usage\n(%)", fontsize=10, fontweight="bold")
    if derived["paged_cap"]:
        ax.set_title(f"Paged KV pool: {derived['paged_cap']:,} blocks", fontsize=9)
    _style_ax(ax)
    ax.set_ylim(0, 105)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.75)
    ax_state = ax.twinx()
    if data["state_pool"]["ts"]:
        ax_state.plot(
            _elapsed_min(data["state_pool"]["ts"], t0),
            data["state_pool"]["used_pct"],
            color="#F472B6", linewidth=1.4, linestyle="--",
            label="state pool used",
        )
        ax_state.legend(loc="lower right", fontsize=8, framealpha=0.75)
    ax_state.set_ylim(0, 105)
    ax_state.set_ylabel("State pool\n(%)", fontsize=9, fontweight="bold", color="#F472B6")
    ax_state.tick_params(axis="y", colors="#F472B6")

    # --- 4. Prefill batches, binned ---
    ax = axes[3]
    pem, req_rate, tok_rate = _bin_prefill(data["prefill"], t0)
    if pem:
        ax.plot(pem, smooth_data(req_rate), color="#4ECB71", linewidth=1.3,
                label=f"new seqs/s ({PREFILL_BIN_SECONDS:.0f}s bins)")
        ax.set_ylabel("Prefill\nnew seqs/s", fontsize=10, fontweight="bold")
        ax.legend(loc="upper left", fontsize=8)
        ax2 = ax.twinx()
        ax2.plot(pem, smooth_data(tok_rate), color="#FFD93D", linewidth=1.2,
                 label="new tokens/s")
        ax2.set_ylabel("new tokens/s", fontsize=9, color="#FFD93D")
        ax2.tick_params(axis="y", colors="#FFD93D")
        ax2.set_ylim(bottom=0)
        ax2.legend(loc="upper right", fontsize=8)
    else:
        ax.text(0.5, 0.5, "no 'Scheduled prefill batch' lines",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=10, color="#AAAAAA")
        ax.set_ylabel("Prefill", fontsize=10, fontweight="bold")
    _style_ax(ax)

    # --- 5. Waiting requests (queue depth) ---
    ax = axes[4]
    ax.plot(em, eng["waiting"], color="#FB923C", linewidth=1.2,
            label=f"engine {primary} waiting")
    if derived["last_waiting_min"] is not None and (derived["idle_after_min"] or 0) >= 1.0:
        x = derived["last_waiting_min"]
        ax.axvline(x=x, color="#FF6B6B", linestyle="--", linewidth=1.4, alpha=0.9)
        ax.annotate(
            f"last waiting>0 @ {x:.1f} min\n"
            f"idle after {derived['idle_after_min']:.1f} min",
            xy=(x, max(derived["max_waiting"] or 0, 1)),
            xytext=(8, 0), textcoords="offset points",
            color="#FF6B6B", fontsize=9, fontweight="bold", va="top",
        )
    elif derived["waiting_samples"] == 0:
        ax.text(0.99, 0.9, "waiting stayed 0",
                ha="right", va="top", transform=ax.transAxes, fontsize=9, color="#AAAAAA")
    ax.set_ylabel("Waiting requests\n(queue)", fontsize=10, fontweight="bold")
    _style_ax(ax)
    ymax = max(5, int((derived["max_waiting"] or 0) * 1.8))
    ax.set_ylim(0, ymax)
    ax.legend(loc="upper right", fontsize=8)

    # --- 6. Instantaneous TPOT = running / gen ---
    ax = axes[5]
    tpot_ts, tpot = _inst_tpot(eng)
    if tpot_ts:
        tem = _elapsed_min(tpot_ts, t0)
        ax.plot(tem, tpot, color="#00D9FF", linewidth=1.0, alpha=0.3, label="instantaneous")
        ax.plot(tem, smooth_data(tpot), color="#FFD93D", linewidth=1.6,
                label=f"smoothed (win={SMOOTH_WINDOW})")
        p99 = float(np.percentile(tpot, 99))
        cap = min(400.0, max(100.0, p99 * 1.3))
        ax.set_ylim(0, cap)
    ax.axhline(y=TPOT_TARGET_MS, color="#FF6B6B", linestyle="--", linewidth=1.3,
               alpha=0.85, label=f"TPOT target {TPOT_TARGET_MS:.0f} ms")
    ax.set_ylabel("TPOT (ms)\nrunning / gen", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="best", fontsize=8)
    ax.text(
        0.99, 0.05,
        "no per-request ReqTimeStats in Atom logs — instantaneous only",
        ha="right", va="bottom", transform=ax.transAxes, fontsize=8, color="#AAAAAA",
    )

    # --- 7. Prefix cache hit rate ---
    ax = axes[6]
    ax.plot(em, eng["hit"], color="#00D9FF", linewidth=1.3, label="prefix cache hit rate")
    interval = data["cache_interval"]
    if interval["ts"]:
        iem = _elapsed_min(interval["ts"], t0)
        ax.plot(iem, interval["hit"], color="#4ECB71", linewidth=1.2, marker="o",
                markersize=3, label="interval hit")
        ax.plot(iem, interval["compressed_hit"], color="#FFD93D", linewidth=1.1,
                linestyle="--", label="compressed hit")
    ax.set_ylabel("Cache hit rate\n(%)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 105)
    _style_ax(ax)
    ax.legend(loc="center left", fontsize=8, framealpha=0.75)
    ax_loss = ax.twinx()
    if interval["ts"]:
        ax_loss.plot(iem, interval["lost_checkpoint"], color="#FF6B6B", linewidth=1.2,
                     label="lost to checkpoint")
        ax_loss.plot(iem, interval["unreachable"], color="#FB923C", linewidth=1.1,
                     linestyle="--", label="unreachable")
        ax_loss.legend(loc="center right", fontsize=8, framealpha=0.75)
    else:
        ax_loss.set_yticks([])
    ax_loss.set_ylabel("Miss detail\n(%)", fontsize=9, fontweight="bold", color="#FF6B6B")
    ax_loss.tick_params(axis="y", colors="#FF6B6B")
    ax_loss.set_ylim(bottom=0)

    # --- 8. Prefill delayer (per-interval share of decisions) ---
    # The logged hold_rate is cumulative from startup, so it drifts after the
    # mix has already changed. Stack the interval deltas instead. fire_* plus
    # hold partition `total`; hold_decode_interval is a subset of hold.
    ax = axes[7]
    delayer = data["delayer"]
    totals = delayer["counts"].get("total") or []
    if len(delayer["ts"]) >= 2 and totals:
        dem = _elapsed_min(delayer["ts"], t0)[1:]
        delta_total = _positive_deltas(totals)
        order = [
            ("hold", "hold", "#FFD93D"),
            ("fire_vacuous", "vacuous", "#00D9FF"),
            ("fire_kv", "kv full", "#FF6B6B"),
            ("fire_stall", "stall", "#4ECB71"),
            ("fire_fill", "fill", "#A78BFA"),
            ("fire_ttft", "ttft", "#F472B6"),
            ("fire_partial", "partial", "#FB923C"),
            ("fire_queue_ms", "queue ms", "#38BDF8"),
            ("fire_nodecode", "no decode", "#FFFFFF"),
        ]
        shares, labels, colors = [], [], []
        for key, nice, color in order:
            values = delayer["counts"].get(key)
            if not values:
                continue
            share = [
                100.0 * d / t if t else 0.0
                for d, t in zip(_positive_deltas(values), delta_total)
            ]
            if sum(share) <= 0:
                continue
            shares.append(share)
            labels.append(nice)
            colors.append(color)
        if shares:
            ax.stackplot(dem, *shares, labels=labels, colors=colors, alpha=0.9)
            ax.legend(loc="upper left", fontsize=7, ncol=3, framealpha=0.75)
        ax.set_ylim(0, 100)
    else:
        ax.text(0.5, 0.5, "no PrefillDelayer stats in this log",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=10, color="#AAAAAA")
        ax.set_ylim(0, 1)
    ax.set_ylabel("Delayer decisions\n(% this interval)", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.3, linestyle="--")

    # --- 9. Speculative acceptance length (tokens committed per forward) ---
    ax = axes[8]
    mtp = data["mtp"]
    if mtp["interval_ts"]:
        iem = _elapsed_min(mtp["interval_ts"], t0)
        mean_al = float(np.mean(mtp["interval_al"]))
        ax.plot(iem, mtp["interval_al"], color="#00D9FF", linewidth=1.0, alpha=0.35,
                label="interval AL")
        ax.plot(iem, smooth_data(mtp["interval_al"]), color="#FFD93D", linewidth=1.8,
                label=f"interval smoothed (mean {mean_al:.2f})")
        if mtp["cumulative_ts"]:
            ax.plot(
                _elapsed_min(mtp["cumulative_ts"], t0), mtp["cumulative_al"],
                color="#F472B6", linewidth=1.4,
                label=f"cumulative (last {mtp['cumulative_al'][-1]:.2f})",
            )
        ax.annotate(f"{mean_al:.2f}", xy=(iem[-1], mtp["interval_al"][-1]),
                    xytext=(6, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=9, fontweight="bold",
                    color="#FFD93D",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#1a1a1a",
                              ec="#FFD93D", alpha=0.85))
        hi = max(mtp["interval_al"])
        ax.set_ylim(0, max(2.0, hi * 1.25))
    else:
        ax.text(0.5, 0.5, "no [MTP Stats Interval] acceptance length in this log",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=10, color="#AAAAAA")
        ax.set_ylim(0, 1)
    ax.set_ylabel("Acceptance length\n(tokens/forward)", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.3, linestyle="--")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", fontsize=8)

    axes[-1].set_xlabel("Elapsed time (minutes)", fontsize=11, fontweight="bold")
    axes[-1].tick_params(axis="x", labelbottom=True)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    _save_or_show(fig, output_path)


def plot_overlay(runs: List[Tuple[str, Dict, Dict]], output_path: Optional[str]):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(5, 1, figsize=(15, 17), sharex=True)
    ax_gen, ax_run, ax_kv, ax_wait, ax_al = axes

    print("\n--- Overlay summary ---")
    for idx, (label, data, derived) in enumerate(runs):
        color = RUN_COLORS[idx % len(RUN_COLORS)]
        t0 = derived["t0"]
        primary = derived["primary"]
        if t0 is None or primary is None:
            continue
        e = data["engine"][primary]
        em = _elapsed_min(e["ts"], t0)
        ax_gen.plot(
            em, smooth_by_minutes(em, e["gen"]),
            color=color, linewidth=1.8, alpha=0.95, label=label,
        )
        ax_run.plot(em, e["running"], color=color, linewidth=1.3, alpha=0.9, label=label)
        ax_kv.plot(em, e["kv"], color=color, linewidth=1.3, alpha=0.9, label=label)
        ax_wait.plot(em, e["waiting"], color=color, linewidth=1.3, alpha=0.9, label=label)
        if data["mtp"]["interval_ts"]:
            al = data["mtp"]["interval_al"]
            iem = _elapsed_min(data["mtp"]["interval_ts"], t0)
            ax_al.plot(
                iem, smooth_by_minutes(iem, al),
                color=color, linewidth=1.8, alpha=0.95,
                label=f"{label} (mean {float(np.mean(al)):.2f})",
            )
        gen = "n/a" if derived["mean_gen"] is None else f"{derived['mean_gen']:.0f}"
        kv = "n/a" if derived["max_kv"] is None else f"{derived['max_kv']:.0f}%"
        print(f"  {label}: gen_avg={gen}, kv_max={kv}, "
              f"evictions={derived['evicted_total']}, "
              f"waiting>0 samples={derived['waiting_samples']}")

    ax_gen.set_ylabel("Gen throughput (tokens/s)", fontsize=11, fontweight="bold")
    ax_gen.set_title(
        f"Atom metrics — comparison (gen and acceptance length, {OVERLAY_SMOOTH_MIN:.0f} min smooth)",
        fontsize=14, fontweight="bold",
    )
    ax_run.set_ylabel("Running requests", fontsize=11, fontweight="bold")
    ax_kv.set_ylabel("GPU KV usage (%)", fontsize=11, fontweight="bold")
    ax_kv.axhline(y=90, color="yellow", linestyle="--", linewidth=1, alpha=0.5, label="90%")
    ax_kv.set_ylim(0, 105)
    ax_wait.set_ylabel("Waiting requests", fontsize=11, fontweight="bold")
    ax_al.set_ylabel("Acceptance length\n(tokens/forward)", fontsize=11, fontweight="bold")
    ax_al.set_xlabel("Elapsed time (minutes)", fontsize=11, fontweight="bold")
    if not ax_al.lines:
        ax_al.text(0.5, 0.5, "no [MTP Stats Interval] acceptance length in these logs",
                   ha="center", va="center", transform=ax_al.transAxes,
                   fontsize=10, color="#AAAAAA")
    for ax in axes:
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_ylim(bottom=0)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    _save_or_show(fig, output_path)


def _save_or_show(fig, output_path: Optional[str]):
    if output_path:
        fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="#111111")
        print(f"Plot saved to: {output_path}")
    else:
        plt.show()
    plt.close(fig)


def _print_summary(label: str, data: Dict, derived: Dict):
    print(f"\n{'=' * 60}\nParsing: {data['path']}\nLabel: {label}")
    if derived["t0"] is None or derived["primary"] is None:
        print("  no engine stats found")
        return
    e = data["engine"][derived["primary"]]
    print(f"  engine {derived['primary']} samples: {len(e['ts'])}")
    if derived["duration_min"] is not None:
        print(f"  span: {derived['duration_min']:.1f} min")
    if e["gen"]:
        print(f"  gen throughput: avg {np.mean(e['gen']):.1f}  "
              f"min {min(e['gen']):.1f}  max {max(e['gen']):.1f}")
    if derived["mean_gen_running"] is not None:
        print(f"  gen while running>0: {derived['mean_gen_running']:.1f}")
    if derived["mean_gen_waiting"] is not None:
        print(f"  gen while waiting>0: {derived['mean_gen_waiting']:.1f} "
              f"({derived['waiting_samples']} samples)")
    else:
        print("  waiting stayed 0")
    if e["prompt"]:
        print(f"  prompt throughput: avg {np.mean(e['prompt']):.1f}  "
              f"max {max(e['prompt']):.1f}")
    if derived["mean_kv"] is not None:
        print(f"  GPU KV usage: avg {derived['mean_kv']:.1f}%  max {derived['max_kv']:.1f}%")
    if derived["final_hit"] is not None:
        print(f"  prefix cache hit rate (last): {derived['final_hit']:.1f}%")
    print(f"  prefill batches: {len(data['prefill']['ts'])}")
    print(f"  KV evictions (cumulative): {derived['evicted_total']}")
    if derived["tpot_p50"] is not None:
        print(f"  instantaneous TPOT: p50 {derived['tpot_p50']:.1f} ms  "
              f"p99 {derived['tpot_p99']:.1f} ms")
    if derived["last_waiting_min"] is not None:
        print(f"  last waiting>0 @ {derived['last_waiting_min']:.1f} min, "
              f"idle after that {derived['idle_after_min']:.1f} min")
    mtp = data["mtp"]
    if mtp["interval_al"]:
        print(f"  acceptance length: avg {np.mean(mtp['interval_al']):.2f}  "
              f"min {min(mtp['interval_al']):.2f}  max {max(mtp['interval_al']):.2f}  "
              f"(n={len(mtp['interval_al'])})")
        if mtp["cumulative_al"]:
            print(f"  acceptance length cumulative (last): {mtp['cumulative_al'][-1]:.2f}")
    else:
        print("  acceptance length: not in this log")
    print(f"  delayer samples: {len(data['delayer']['ts'])}")
    print(f"  engines: {derived['engines']}")


def plot(log_paths, labels=None, output_path=None):
    if isinstance(log_paths, str):
        log_paths = [log_paths]
    if labels is None:
        labels = [Path(p).parent.name for p in log_paths]

    runs = []
    for path, label in zip(log_paths, labels):
        data = parse_log_file(path)
        derived = compute_derived(data)
        _print_summary(label, data, derived)
        if derived["t0"] is None or derived["primary"] is None:
            print(f"WARNING: no usable data in {path}. Skipping.")
            continue
        runs.append((label, data, derived))

    if not runs:
        print("\nERROR: no valid data found in any log file.")
        return 1

    print(f"\n{'=' * 60}")
    if len(runs) == 1:
        print("Rendering single-run dashboard...")
        label, data, derived = runs[0]
        plot_single(data, derived, output_path, label)
    else:
        print(f"Rendering overlay comparison for {len(runs)} runs...")
        plot_overlay(runs, output_path)
    print("Done!")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Visualize Atom server logs (running requests, KV cache, "
            "throughput, queue, prefill, cache hit rate, evictions, "
            "prefill delayer). One log draws a dashboard; several logs "
            "draw an overlay."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 utils/visualize_atom_logs.py logs/<run>/server/atom.log "
            "-o atom_dashboard.png\n"
            "  python3 utils/visualize_atom_logs.py a/atom.log b/atom.log "
            "-l A B -o overlay.png\n"
        ),
    )
    parser.add_argument("log_paths", type=str, nargs="+",
                        help="Path(s) to atom.log. Multiple paths draw an overlay.")
    parser.add_argument("-l", "--labels", type=str, nargs="+", default=None,
                        help="Optional labels (default: parent directory names).")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output PNG path. Omit to open an interactive window.")
    args = parser.parse_args()

    for path in args.log_paths:
        if not Path(path).exists():
            print(f"ERROR: Log file not found: {path}")
            return 1
    if args.labels and len(args.labels) != len(args.log_paths):
        print(f"ERROR: #labels ({len(args.labels)}) must match #logs ({len(args.log_paths)})")
        return 1
    return plot(args.log_paths, args.labels, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
