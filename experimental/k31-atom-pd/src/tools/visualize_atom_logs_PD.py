#!/usr/bin/env python3
"""
visualize_atom_logs_PD.py — dashboard for an Atom prefill/decode (P/D) run
with N prefill servers and M decode servers (1P/1D, 1P/2D, 2P/2D, ...).

Every prefill*/ and decode*/ directory under the run gets its own line (one
colour per node, legend = directory name) plus the aggregate where the quantity
is a rate. With one prefill and one decode directory the output matches the
original single-pair dashboard. With several prefills a "router routing
decisions" panel audits session affinity from the router's sampled
`mesh::route` lines (pool, policy, branch hit/new/rebind, chosen worker).
Optional panels (prefill load-pin, patch 0110; [CONV-EVICT], patch 0111) are
appended at the bottom when those log lines exist.

One prefill server (kv_producer) and N decode servers (kv_consumer) behind an
atomesh router; Mooncake moves
the MLA KV and the KDA state image from prefill to decode. All panels share
one UTC wall-clock axis (`[atom HH:MM:SS]` is UTC on both nodes).

Expected run layout (auto-discovered, override with --prefill/--decode/...):
  <run>/prefill*/prefill-*.log    one directory per prefill server (prefill, prefillB, ...)
  <run>/decode*/decode-*.log      one directory per decode server (decode, decodeB, ...)
  <run>/router/router-*.log       atomesh router (optional)
  <run>/client/...                lm_eval log, or the MLPerf endpoints client
                                  (events.jsonl -> conversation id, turn, TTFT)

Log lines used
  both    Engine 000: Avg prompt/generation throughput, Running, Waiting, GPU KV
          Request N arrived, input tokens: N
          [Cache Pool] / [Pool Pressure] (paged and state pools)
  prefill Scheduled prefill batch: ... (done: [..], new: [..]), req_ids: (..)
          [PRODUCER] ... transfer failed / RDMA chunk error ... after T s
          transfer_engine_py.cpp ... Sync batch data transfer timeout
          LMCache ... Stored N out of total N tokens. size: X GB, cost Y ms
          [OFFLOAD-PERF] {...lookup_hit_tokens, lookup_prompt_tokens...}
          Abandoned N offload save(s) ...
          kimi_k3 offload: state tier up, entry=30.12 MiB (KDA state image)
  decode  PD backpressure: parked=N, waiting=N, running=N, resident=N/M, kv_usage=F
          [CONSUMER] req N has waited 30s for its producer ranks (logged once)
          [CONSUMER] Producer reported transfer failure for req N
          KV receive failed for request N; aborting it
          [MTP Stats Interval] Average toks/fwd
  router  http_request{... uri=/v1/chat/completions ... status_code=S latency=us}

KV transfer time is MEASURED, not inferred: the decode exports
`atom:pd_kv_transfer_seconds` (park -> every producer stage reported, incl.
dispatch/handshake/notify) and `atom:request_queue_time_seconds` (engine receipt
-> first real forward, incl. the KV wait); aiperf saves them per DP rank in
<run>/results/**/aiperf_artifacts/server_metrics_export.csv (+ .json with 1-s
timeslices) when the client finishes. Live snapshots have no such file yet: the
dashboard then shows only the 30-s stall watch and a Little's-law mean of the
decode wait (admission + KV) from the engines' Waiting counts, labelled as an
estimate. The former FIFO "decode arrival -> KV landed" estimate was removed: it
inferred landing from `PD backpressure` lines (logged every 1000 scheduler ticks)
and from one engine's Waiting==0 lines (10-s cadence), so on a DP16 decode it
mostly measured the sampling gap (p50 6-8 s where the histogram says ~0.2 s).

Bytes moved follow what the connector actually sends (suffix-only receive +
whole-state receive, patches 0028/0025): per request
  (prompt tokens - prefix the decode holds) x 17,280 B  (Kimi-K3.1: 24 MLA layers
  x 576 B fp8 + 24 DSA-indexer layers x 144 B)  +  the whole state slot (KDA
  conv/SSM + DSpark ring; decode `slot_bytes=`, 366 MiB).
The held share comes from the decode's [Cache Stats Interval] Cached/total
counters (token-weighted over the run), so per-request bytes are an estimate;
the token totals are not.

Prefill and decode keep separate request counters. Requests are paired by
input-token count in arrival order (decode arrival after prefill arrival).

USAGE
  python3 utils/visualize_atom_logs_PD.py <run_dir> [-o pd_dashboard.png]
  python3 utils/visualize_atom_logs_PD.py <run_dir> --prefill p1.log --prefill p2.log --decode d1.log --decode d2.log
"""

import argparse
import json
import re
import sys
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import visualize_atom_logs as base  # noqa: E402
from visualize_atom_logs import (  # noqa: E402
    ANSI_RE, CACHE_INTERVAL_RE, CACHE_POOL_RE, ENGINE_RE, MTP_INTERVAL_RE, POOL_PRESSURE_RE,
    TS_RE, Clock, _save_or_show, smooth_data,
)

RETAINED_RE = re.compile(r"retained-cache (\d+), evicted this interval (\d+) \(total (\d+)\)")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PREFILL_C = "#F472B6"   # prefill node (first prefill)
PREFILL_CS = ["#F472B6", "#FB923C", "#F87171", "#E879F9", "#FCD34D", "#FDA4AF"]  # per prefill dir
DECODE_C = "#00D9FF"    # decode node (first decode)
DECODE_CS = ["#00D9FF", "#A3E635", "#C084FC", "#FDBA74", "#F9A8D4", "#5EEAD4"]  # per decode dir
XFER_C = "#FFD93D"      # transfer
OK_C = "#4ECB71"
FAIL_C = "#FF6B6B"
WARN_C = "#FB923C"
MUTED = "#AAAAAA"

# Bytes on the wire per request (Kimi-K3.1, fp8 KV + fp8 DSA indexer, per decode DP rank).
# Only the PAGE suffix the decode does not hold moves; the per-request state slot moves whole.
MLA_LAYERS = 24
MLA_BYTES_PER_TOKEN_LAYER = 576          # kv_lora 512 + rope 64, fp8
INDEX_LAYERS = 24
INDEX_BYTES_PER_TOKEN_LAYER = 144        # indexer row incl. scale/alignment (decode block_bytes/128 - MLA)
KV_BYTES_PER_TOKEN = MLA_LAYERS * MLA_BYTES_PER_TOKEN_LAYER + INDEX_LAYERS * INDEX_BYTES_PER_TOKEN_LAYER
DEFAULT_STATE_SLOT_BYTES = 383_510_912   # decode `slot_bytes=` (KDA conv+SSM + DSpark ring), 366 MiB
DEFAULT_STATE_MIB = 30.12
KV_METRIC = "atom:pd_kv_transfer_seconds"
QUEUE_METRIC = "atom:request_queue_time_seconds"
TTFT_METRIC = "atom:time_to_first_token_seconds"
SERVER_METRICS = (KV_METRIC, QUEUE_METRIC, TTFT_METRIC)
DEFAULT_TP = 8
TEN_GBE_GBPS = 1.25  # 10 Gb/s line rate in GB/s

# Cumulative hybrid-cache hit split: paged (MLA blocks) vs KDA state vs both.
CACHE_POOLS_RE = re.compile(
    r"\[Cache Pools\] paged-hit: ([\d.]+)%.*?state-hit: ([\d.]+)%.*?"
    r"state-hit\+ckpt: ([\d.]+)%, combined: ([\d.]+)%(?:, binding: (\w+))?"
)
ARRIVED_RE = re.compile(r"Request (\d+) arrived, input tokens: (\d+)")
FANOUT_RE = re.compile(r"Request (\d+) fanned out .*?input tokens: (\d+)")
PD_PREFILL_RE = re.compile(
    r"Scheduled prefill batch: (\d+) reqs, (\d+) new tokens "
    r"\(done: \[([^\]]*)\], new: \[([^\]]*)\]\), req_ids: \(([^)]*)\)"
)
BACKPRESSURE_RE = re.compile(
    r"PD backpressure: parked=(\d+), waiting=(\d+), running=(\d+), "
    r"resident=(\d+)/(\d+), kv_usage=([\d.]+)"
)
STALL_RE = re.compile(r"\[CONSUMER\] req (\d+) has waited (\d+)s for its producer ranks")
CONS_FAIL_RE = re.compile(r"\[CONSUMER\] Producer reported transfer failure for req (\d+)")
CONS_EXPIRE_RE = re.compile(r"\[CONSUMER\] req (\d+): producer ranks .*failing it")
RECV_FAIL_RE = re.compile(r"KV receive failed for request (\d+)")
PROD_FAIL_RE = re.compile(r"\[PRODUCER\] transfer failed for req (\d+)")
PROD_PART_FAIL_RE = re.compile(r"\[PRODUCER\] (block|slot|staged MLA) transfer failed for req (\d+)")
RDMA_ERR_RE = re.compile(
    r"\[PRODUCER\] (block|slot) RDMA chunk error (-?\d+) for req (\d+) .*?"
    r"\(entries (\d+)-(\d+)/(\d+)\) after ([\d.]+)s"
)
GLOG_RE = re.compile(r"^[IWEF](\d{8}) (\d{2}:\d{2}:\d{2})\.\d+")
SYNC_TIMEOUT_RE = re.compile(r"Sync batch data transfer timeout after (\d+)ns")
LMC_TS_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}),\d+\] LMCache")
LMC_STORED_RE = re.compile(
    r"\[req_id=(\S+?)\] Stored (\d+) out of total (\d+) tokens\. size: ([\d.]+) GB, "
    r"cost ([\d.]+) ms, throughput: ([\d.]+) GB/s"
)
OFFLOAD_PERF_RE = re.compile(r"\[OFFLOAD-PERF\] (\{.*)")
ABANDONED_RE = re.compile(r"Abandoned (\d+) offload save\(s\)")
STATE_TIER_RE = re.compile(r"state tier up, entry=([\d.]+) MiB")
IMAGE_BYTES_RE = re.compile(r"image_bytes=(\d+)")
SLOT_BYTES_RE = re.compile(r"slot_bytes=(\d+)")
CACHE_OF_RE = re.compile(r"Unreachable: [\d.]+% of (\d+)")
ENGINE_ID_RE = re.compile(r"engine_id=(\d+\.\d+\.\d+\.\d+):")
LAYOUT_TP_RE = re.compile(r":tp=(\d+):")
ROUTER_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}).*?method=POST uri=(\S+) .*?"
    r"status_code=(\d+) latency=(\d+)"
)
ROUTE_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}).*?mesh::route: .*?Selected worker pool=\"(\w+)\" "
    r"policy=\"(\w+)\" branch=\"(\w+)\" worker=\"([^\"]+)\"(?: active_requests=(\d+))?"
)
LOAD_PIN_RE = re.compile(
    r"\[Cache Stats offload\] load-pin: pinned_blocks=(\d+) \(([\d.]+)% of (\d+)\), "
    r"parked_loads=(\d+), cap=([\d.]+), deferred interval=(\d+) \(total (\d+)\)"
)
CONV_EVICT_RE = re.compile(r"\[CONV-EVICT\] (.*)")
KV_INT_RE = re.compile(r"(\w+)=(\d+)")
EVENT_HEAD_RE = re.compile(
    r'"event_type":"([\w.]+)","timestamp_ns":(\d+),"sample_uuid":"(\w*)",'
    r'"conversation_id":"([^"]*)","turn":(null|\d+)'
)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def _ints(text: str) -> List[int]:
    return [int(x) for x in text.replace(",", " ").split()]


def parse_server_log(path: str) -> Dict:
    """One pass over an Atom server log (prefill or decode role)."""
    clock = Clock()
    d = {
        "path": path,
        "engine": defaultdict(base._empty_engine),
        "arrivals": [],            # (ts, req_id, input_tokens)
        "prefill": [],             # (ts, [(rid, done, new)])
        "cache_pool": {"ts": [], "used_pct": [], "retained": [], "evicted": [], "evicted_total": []},
        "state_pool": {"ts": [], "used_pct": [], "paged_pct": []},
        "backpressure": [],        # (ts, parked, waiting, running, resident, max, kv)
        "stalls": {},              # rid -> first ts
        "cons_fail": {},           # rid -> ts
        "recv_fail": {},           # rid -> ts
        "prod_fail": {},           # rid -> ts
        "prod_part_fail": [],      # (ts, kind, rid)
        "rdma_err": [],            # (ts, kind, rid, entries, after_s)
        "sync_timeout": [],        # ts
        "lmc_store": [],           # (ts, tokens, size_gb, cost_ms, gbps)
        "offload_perf": [],        # (ts, dict)
        "abandoned": [],           # (ts, n)
        "mtp": {"ts": [], "al": []},
        "cache_pools": [],         # (ts, paged%, state%, state+ckpt%, combined%) cumulative
        "cache_interval": [],      # (ts, hit%, compressed-hit%, lost-to-ckpt%) per interval
        "load_pin": [],            # (ts, pinned, pct, pool, parked, cap, deferred_int, deferred_tot)
        "conv_evict": [],          # (ts, {interval counters}, {cumulative counters})
        "state_mib": None,
        "tp": None,
        "cache_counts": [],        # (ts, reqs, cached tokens, prompt tokens) per [Cache Stats Interval]
        "slot_bytes": None,
        "host_ip": None,
        "name": Path(path).parent.name,
    }
    with open(path, "r", errors="replace") as f:
        for raw in f:
            line = ANSI_RE.sub("", raw).replace("\r", "")
            if line.startswith("[20") and "LMCache" in line[:40]:
                m = LMC_TS_RE.match(line)
                s = LMC_STORED_RE.search(line) if m else None
                if s:
                    ts = clock.parse(m.group(2))
                    d["lmc_store"].append((ts, int(s.group(2)), float(s.group(4)),
                                           float(s.group(5)), float(s.group(6))))
                continue
            if line[:1] in "IWEF" and line[1:3] == "20":
                g = GLOG_RE.match(line)
                if g and SYNC_TIMEOUT_RE.search(line):
                    d["sync_timeout"].append(clock.parse(g.group(2)))
                continue
            ts_m = TS_RE.search(line)
            if ts_m is None:
                continue
            ts = clock.parse(ts_m.group(1))

            if "joint kv:" in line or "state checkpoints:" in line:
                continue
            if "PD backpressure" in line:
                m = BACKPRESSURE_RE.search(line)
                if m:
                    v = [int(m.group(i)) for i in range(1, 6)]
                    d["backpressure"].append((ts, *v, float(m.group(6))))
                continue
            if "[CONSUMER]" in line:
                m = STALL_RE.search(line)
                if m:
                    d["stalls"].setdefault(int(m.group(1)), ts)
                    continue
                m = CONS_FAIL_RE.search(line) or CONS_EXPIRE_RE.search(line)
                if m:
                    d["cons_fail"].setdefault(int(m.group(1)), ts)
                continue
            if "[PRODUCER]" in line:
                m = RDMA_ERR_RE.search(line)
                if m:
                    d["rdma_err"].append((ts, m.group(1), int(m.group(3)),
                                          int(m.group(6)), float(m.group(7))))
                    continue
                m = PROD_FAIL_RE.search(line)
                if m:
                    d["prod_fail"].setdefault(int(m.group(1)), ts)
                    continue
                m = PROD_PART_FAIL_RE.search(line)
                if m:
                    d["prod_part_fail"].append((ts, m.group(1), int(m.group(2))))
                continue
            m = ENGINE_RE.search(line)
            if m:
                e = d["engine"][int(m.group(1))]
                e["ts"].append(ts)
                e["prompt"].append(float(m.group(2)))
                e["gen"].append(float(m.group(3)))
                e["running"].append(int(m.group(4)))
                e["waiting"].append(int(m.group(5)))
                e["kv"].append(float(m.group(6)))
                e["hit"].append(float(m.group(7)))
                continue
            # Prefix hit rate "n/a" fails ENGINE_RE; keep the sample anyway.
            if "Engine " in line and "Prefix cache hit rate: n/a" in line:
                m = ENGINE_RE.search(line.replace("hit rate: n/a", "hit rate: 0.0%"))
                if m:
                    e = d["engine"][int(m.group(1))]
                    e["ts"].append(ts)
                    e["prompt"].append(float(m.group(2)))
                    e["gen"].append(float(m.group(3)))
                    e["running"].append(int(m.group(4)))
                    e["waiting"].append(int(m.group(5)))
                    e["kv"].append(float(m.group(6)))
                    e["hit"].append(float("nan"))
                continue
            m = ARRIVED_RE.search(line) or FANOUT_RE.search(line)
            if m:
                d["arrivals"].append((ts, int(m.group(1)), int(m.group(2))))
                continue
            if "Scheduled prefill batch" in line:
                m = PD_PREFILL_RE.search(line)
                if m:
                    done, new, rids = _ints(m.group(3)), _ints(m.group(4)), _ints(m.group(5))
                    d["prefill"].append((ts, list(zip(rids, done, new))))
                continue
            if "KV receive failed" in line:
                m = RECV_FAIL_RE.search(line)
                if m:
                    d["recv_fail"].setdefault(int(m.group(1)), ts)
                continue
            if "[OFFLOAD-PERF]" in line:
                m = OFFLOAD_PERF_RE.search(line)
                if m:
                    merged = {}
                    for part in m.group(1).split(" | "):
                        try:
                            merged.update(json.loads(part))
                        except ValueError:
                            pass
                    d["offload_perf"].append((ts, merged))
                continue
            if "Abandoned" in line:
                m = ABANDONED_RE.search(line)
                if m:
                    d["abandoned"].append((ts, int(m.group(1))))
                continue
            if "[MTP Stats Interval]" in line:
                m = MTP_INTERVAL_RE.search(line)
                if m:
                    d["mtp"]["ts"].append(ts)
                    d["mtp"]["al"].append(float(m.group(1)))
                continue
            if "[Cache Pools]" in line:
                m = CACHE_POOLS_RE.search(line)
                if m:
                    d["cache_pools"].append((ts, *(float(m.group(i)) for i in range(1, 5))))
                continue
            if "load-pin:" in line:
                m = LOAD_PIN_RE.search(line)
                if m:
                    d["load_pin"].append((ts, int(m.group(1)), float(m.group(2)), int(m.group(3)),
                                          int(m.group(4)), float(m.group(5)), int(m.group(6)),
                                          int(m.group(7))))
                continue
            if "[CONV-EVICT]" in line:
                m = CONV_EVICT_RE.search(line)
                if m:
                    head, _, tail = m.group(1).partition("| cumulative:")
                    d["conv_evict"].append((ts, {k: int(v) for k, v in KV_INT_RE.findall(head)},
                                            {k: int(v) for k, v in KV_INT_RE.findall(tail)}))
                continue
            if "[Cache Stats Interval]" in line:
                m = CACHE_INTERVAL_RE.search(line)
                if m:
                    d["cache_interval"].append((ts, float(m.group(4)), float(m.group(5)),
                                                float(m.group(6))))
                    o = CACHE_OF_RE.search(line)
                    if o:
                        d["cache_counts"].append((ts, int(m.group(1)), int(m.group(2)), int(o.group(1))))
                continue
            if d["host_ip"] is None and "engine_id=" in line:
                m = ENGINE_ID_RE.search(line)
                if m:
                    d["host_ip"] = m.group(1)
            m = CACHE_POOL_RE.search(line)
            if m:
                d["cache_pool"]["ts"].append(ts)
                d["cache_pool"]["used_pct"].append(float(m.group(2)))
                r = RETAINED_RE.search(line)
                d["cache_pool"]["retained"].append(float(r.group(1)) if r else float("nan"))
                d["cache_pool"]["evicted"].append(float(r.group(2)) if r else float(m.group(3)))
                d["cache_pool"]["evicted_total"].append(float(r.group(3)) if r else float(m.group(4)))
                continue
            m = POOL_PRESSURE_RE.search(line)
            if m:
                pu, pc, su, sc = (int(m.group(i)) for i in range(1, 5))
                d["state_pool"]["ts"].append(ts)
                d["state_pool"]["paged_pct"].append(100.0 * pu / pc if pc else np.nan)
                d["state_pool"]["used_pct"].append(100.0 * su / sc if sc else np.nan)
                continue
            if d["state_mib"] is None and "state tier up" in line:
                m = STATE_TIER_RE.search(line)
                if m:
                    d["state_mib"] = float(m.group(1))
            if "PAGE-backed state checkpoints" in line:
                m = SLOT_BYTES_RE.search(line)
                if m and d["slot_bytes"] is None:
                    d["slot_bytes"] = int(m.group(1))
                m = IMAGE_BYTES_RE.search(line)
                if m and d["state_mib"] is None:
                    d["state_mib"] = int(m.group(1)) / 2**20
                m = LAYOUT_TP_RE.search(line)
                if m:
                    d["tp"] = int(m.group(1))
    d["engine"] = dict(d["engine"])
    return d


def parse_router_log(path: str, day0: datetime) -> Dict:
    """POST completions: finish time, latency (s), status, uri."""
    out = {"path": path, "finish": [], "start": [], "latency_s": [], "status": [],
           "routes": []}   # (ts, pool, policy, branch, worker, active_requests)
    ref_date = None

    def to_atom(dt):
        nonlocal ref_date
        if ref_date is None:
            # Map onto the Atom clock (day 0 = the server log's first day).
            tod = dt - datetime.combine(dt.date(), datetime.min.time())
            guess = datetime(1900, 1, 1) + tod
            ref_date = dt.date() if guess >= day0 - timedelta(hours=12) else \
                dt.date() - timedelta(days=1)
        return datetime(1900, 1, 1) + (dt - datetime.combine(ref_date, datetime.min.time()))

    with open(path, "r", errors="replace") as f:
        for raw in f:
            if "Selected worker" in raw and "mesh::route" in raw:
                m = ROUTE_RE.search(ANSI_RE.sub("", raw))
                if m:
                    dt = datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H:%M:%S")
                    out["routes"].append((to_atom(dt), m.group(3), m.group(4), m.group(5), m.group(6),
                                          int(m.group(7)) if m.group(7) else None))
                continue
            if "status_code" not in raw or "POST" not in raw:
                continue
            line = ANSI_RE.sub("", raw)
            m = ROUTER_RE.search(line)
            if not m or "completions" not in m.group(3):
                continue
            dt = datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H:%M:%S")
            t = to_atom(dt)
            lat = int(m.group(5)) / 1e6
            out["finish"].append(t)
            out["start"].append(t - timedelta(seconds=lat))
            out["latency_s"].append(lat)
            out["status"].append(int(m.group(4)))
    return out


def parse_client_events(path: str) -> Dict:
    """Endpoints client events.jsonl: per sample issue/first/complete (monotonic ns)."""
    samples: Dict[str, Dict] = {}
    with open(path, "r", errors="replace") as f:
        for line in f:
            if '"sample.' not in line[:40] or "recv_non_first" in line[:45]:
                continue
            m = EVENT_HEAD_RE.search(line[:400])
            if not m:
                continue
            kind, ns, uuid, conv, turn = m.groups()
            s = samples.setdefault(uuid, {"conv": conv, "turn": None if turn == "null" else int(turn)})
            s[kind.split(".", 1)[1]] = int(ns)
    return {"path": path, "samples": samples}


# ---------------------------------------------------------------------------
# Derivations
# ---------------------------------------------------------------------------

def _primary(d: Dict) -> Optional[Dict]:
    return d["engine"][min(d["engine"])] if d["engine"] else None


def merge_decodes(Ds: List[Dict]) -> Dict:
    """Aggregate view over all decode servers for the time-series panels.
    Request ids are per-server counters, so rid-keyed dicts are re-keyed to
    (decode index, rid); arrivals carry the decode index in a 4th field."""
    M = {"path": ", ".join(d["path"] for d in Ds), "engine": {}, "name": "decode"}
    for key in ("backpressure", "sync_timeout", "lmc_store", "offload_perf", "abandoned",
                "cache_pools", "cache_interval", "prod_part_fail", "rdma_err", "load_pin", "conv_evict"):
        M[key] = sorted((x for d in Ds for x in d[key]), key=lambda x: x[0])
    M["arrivals"] = sorted(((ts, (i, rid), tok) for i, d in enumerate(Ds) for ts, rid, tok in d["arrivals"]),
                           key=lambda x: (x[0], x[1]))
    for key in ("stalls", "cons_fail", "recv_fail", "prod_fail"):
        M[key] = {(i, rid): ts for i, d in enumerate(Ds) for rid, ts in d[key].items()}
    M["mtp"] = {"ts": [t for d in Ds for t in d["mtp"]["ts"]], "al": [a for d in Ds for a in d["mtp"]["al"]]}
    M["state_mib"] = next((d["state_mib"] for d in Ds if d["state_mib"]), None)
    M["tp"] = next((d["tp"] for d in Ds if d["tp"]), None)
    M["cache_counts"] = sorted((x for d in Ds for x in d["cache_counts"]), key=lambda x: x[0])
    M["slot_bytes"] = next((d["slot_bytes"] for d in Ds if d["slot_bytes"]), None)
    # Merged primary engine: per-sample union, sorted by time (used for the window only).
    eng = base._empty_engine()
    rows = sorted((t, i, k) for i, d in enumerate(Ds) for k, t in enumerate(_primary(d)["ts"]))
    for t, i, k in rows:
        e = _primary(Ds[i])
        for f in eng:
            eng[f].append(e[f][k])
    M["engine"] = {0: eng}
    return M


def merge_prefills(Ps: List[Dict]) -> Dict:
    """Aggregate view over all prefill servers. Request ids are per-server
    counters, so they are re-keyed to (prefill index, rid) in arrivals, the
    scheduled-batch rows and the rid-keyed failure dicts."""
    M = {"path": ", ".join(p["path"] for p in Ps), "engine": {}, "name": "prefill"}
    for key in ("backpressure", "sync_timeout", "lmc_store", "offload_perf", "abandoned",
                "cache_pools", "cache_interval", "prod_part_fail", "rdma_err", "load_pin", "conv_evict"):
        M[key] = sorted((x for p in Ps for x in p[key]), key=lambda x: x[0])
    M["arrivals"] = sorted(((ts, (i, rid), tok) for i, p in enumerate(Ps) for ts, rid, tok in p["arrivals"]),
                           key=lambda x: (x[0], x[1]))
    M["prefill"] = sorted(((ts, [((i, rid), done, new) for rid, done, new in rows])
                           for i, p in enumerate(Ps) for ts, rows in p["prefill"]), key=lambda x: x[0])
    for key in ("stalls", "cons_fail", "recv_fail", "prod_fail"):
        M[key] = {(i, rid): ts for i, p in enumerate(Ps) for rid, ts in p[key].items()}
    M["mtp"] = {"ts": [t for p in Ps for t in p["mtp"]["ts"]], "al": [a for p in Ps for a in p["mtp"]["al"]]}
    M["cache_pool"] = {"ts": [], "used_pct": [], "retained": [], "evicted": [], "evicted_total": []}
    M["state_pool"] = {"ts": [], "used_pct": [], "paged_pct": []}
    for sp_key in ("cache_pool", "state_pool"):
        rows = sorted((t, i, k) for i, p in enumerate(Ps) for k, t in enumerate(p[sp_key]["ts"]))
        for t, i, k in rows:
            for f in M[sp_key]:
                M[sp_key][f].append(Ps[i][sp_key][f][k])
    M["state_mib"] = next((p["state_mib"] for p in Ps if p["state_mib"]), None)
    M["tp"] = next((p["tp"] for p in Ps if p["tp"]), None)
    eng = base._empty_engine()
    rows = sorted((t, i, k) for i, p in enumerate(Ps) for k, t in enumerate(_primary(p)["ts"]))
    for t, i, k in rows:
        e = _primary(Ps[i])
        for f in eng:
            eng[f].append(e[f][k])
    M["engine"] = {0: eng}
    return M


def _smooth_sum(series: List[Tuple[list, list]], step_s: float = 10.0):
    """Sum of several rate series on a common grid where all of them have samples."""
    series = [(ts, v) for ts, v in series if len(ts) > 1]
    if not series:
        return [], []
    t0 = max(ts[0] for ts, _ in series)
    t1 = min(ts[-1] for ts, _ in series)
    if t1 <= t0:
        return [], []
    base_t = series[0][0][0]
    grid = np.arange((t0 - base_t).total_seconds(), (t1 - base_t).total_seconds(), step_s)
    total = np.zeros_like(grid)
    for ts, v in series:
        x = np.array([(t - base_t).total_seconds() for t in ts])
        total += np.interp(grid, x, np.asarray(v, dtype=float))
    return [base_t + timedelta(seconds=float(g)) for g in grid], total


def prefill_requests(p: Dict) -> Dict[int, Dict]:
    """Per prefill request: arrival, input tokens, cached (first done), new, done time."""
    reqs: Dict[int, Dict] = {}
    for ts, rid, tok in p["arrivals"]:
        reqs[rid] = {"arrive": ts, "tokens": tok, "cached": None, "new": 0,
                     "first_sched": None, "done": None}
    for ts, rows in p["prefill"]:
        for rid, done, new in rows:
            r = reqs.get(rid)
            if r is None:
                continue
            if r["first_sched"] is None:
                r["first_sched"] = ts
                r["cached"] = done
            r["new"] += new
            if done + new >= r["tokens"] and r["done"] is None:
                r["done"] = ts
    return reqs


def match_requests(p_arr, d_arr) -> Dict[int, int]:
    """decode rid -> prefill rid, pairing equal input-token counts FIFO."""
    queues: Dict[int, deque] = defaultdict(deque)
    for ts, rid, tok in sorted(p_arr, key=lambda x: (x[0], x[1])):
        queues[tok].append((ts, rid))
    out = {}
    for ts, rid, tok in sorted(d_arr, key=lambda x: (x[0], x[1])):
        q = queues.get(tok)
        if q and q[0][0] <= ts:
            out[rid] = q.popleft()[1]
    return out


def find_server_metrics(run_dir: Path, explicit: Optional[str] = None) -> Optional[Path]:
    """aiperf's server_metrics_export.csv under <run>/results/** (newest), or the given path."""
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    hits = list(run_dir.glob("results/**/server_metrics_export.csv"))
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def _parse_buckets(text: str) -> List[Tuple[float, float]]:
    out = []
    for kv in text.split(";"):
        if "=" in kv:
            le, c = kv.split("=", 1)
            out.append((float("inf") if le.strip() == "+Inf" else float(le), float(c)))
    return sorted(out)


def _bucket_pct(buckets: List[Tuple[float, float]], q: float) -> Optional[float]:
    """Percentile from cumulative Prometheus buckets, linear inside a bucket (as aiperf's *_estimate)."""
    if not buckets or buckets[-1][1] <= 0:
        return None
    target = q / 100.0 * buckets[-1][1]
    prev_le, prev_c = 0.0, 0.0
    for le, c in buckets:
        if c >= target:
            if le == float("inf"):
                return prev_le
            frac = (target - prev_c) / (c - prev_c) if c > prev_c else 1.0
            return prev_le + frac * (le - prev_le)
        prev_le, prev_c = le, c
    return prev_le


def _bucket_max(buckets: List[Tuple[float, float]]) -> Optional[float]:
    """Smallest bucket bound that holds every sample ("all <= X s")."""
    if not buckets or buckets[-1][1] <= 0:
        return None
    return next(le for le, c in buckets if c >= buckets[-1][1])


def _bucket_shares(buckets: List[Tuple[float, float]]) -> str:
    """'≤0.2s 59%, ≤0.5s 99.9%, ≤1s 100%': cumulative share at each bound from the first non-empty one
    to the first that holds everything -- the exact content of the histogram, no interpolation."""
    if not buckets or buckets[-1][1] <= 0:
        return ""
    n = buckets[-1][1]
    out = []
    for le, c in buckets:
        if c <= 0 or (100 * c / n < 1 and not out and c < n):
            continue
        out.append(f"≤{le:g}s {100 * c / n:.3g}%" if le != float("inf") else f"all {100:.3g}%")
        if c >= n:
            break
    return ", ".join(out)


def node_ip_map(run_dir: Path, nodes: List[Dict]) -> Dict[str, str]:
    """IP -> node directory name, from the server logs (Mooncake engine_id) and <node>/container.env."""
    ipmap = {d["host_ip"]: d["name"] for d in nodes if d.get("host_ip")}
    for env in run_dir.glob("*/container.env"):
        try:
            for line in env.read_text(errors="replace").splitlines():
                if line.startswith("ATOM_HOST_IP="):
                    ipmap.setdefault(line.split("=", 1)[1].strip(), env.parent.name)
        except OSError:
            pass
    return ipmap


def load_server_metrics(csv_path: Path, ipmap: Dict[str, str]) -> Optional[Dict]:
    """Histograms SERVER_METRICS from aiperf's CSV export, merged per endpoint over DP ranks.

    Returns {"path", "hist": {metric: [stat dict per endpoint]}}; each stat has node, endpoint,
    n, mean, p50/p90/p99 (bucket estimates), le_max (all samples <= this bound), ranks."""
    import csv
    acc: Dict[Tuple[str, str], Dict] = {}
    hdr = None
    with open(csv_path, newline="", errors="replace") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            if row[0] == "Endpoint":
                hdr = {name: i for i, name in enumerate(row)}
                continue
            if not hdr or "count" not in hdr or "buckets" not in hdr or len(row) < len(hdr):
                continue
            if row[1] != "histogram" or row[2] not in SERVER_METRICS:
                continue
            try:
                n = float(row[hdr["count"]] or 0)
                s = float(row[hdr["sum"]] or 0)
            except ValueError:
                continue
            if n <= 0:
                continue
            ep = row[0]
            a = acc.setdefault((row[2], ep), {"n": 0.0, "sum": 0.0, "b": defaultdict(float), "ranks": []})
            a["n"] += n
            a["sum"] += s
            for le, c in _parse_buckets(row[hdr["buckets"]]):
                a["b"][le] += c
            rank = row[hdr["dp_rank"]] if "dp_rank" in hdr else ""
            a["ranks"].append((rank, int(n), s / n))
    if not acc:
        return None
    out = {"path": str(csv_path), "hist": defaultdict(list)}
    for (metric, ep), a in sorted(acc.items()):
        b = sorted(a["b"].items())
        out["hist"][metric].append({
            "endpoint": ep, "node": ipmap.get(ep.split(":")[0], ep), "n": int(a["n"]),
            "mean": a["sum"] / a["n"], "p50": _bucket_pct(b, 50), "p90": _bucket_pct(b, 90),
            "p99": _bucket_pct(b, 99), "le_max": _bucket_max(b), "buckets": b, "shares": _bucket_shares(b),
            "ranks": sorted(a["ranks"], key=lambda r: int(r[0]) if r[0].isdigit() else -1),
        })
    out["hist"] = dict(out["hist"])
    return out


def _epoch_to_atom(ns: int, day0: datetime) -> datetime:
    """UTC epoch ns -> the Atom log clock (1900-01-01 + time of day, day 0 = first log day)."""
    dt = datetime.fromtimestamp(ns / 1e9, timezone.utc).replace(tzinfo=None)
    t = datetime(1900, 1, 1) + (dt - datetime.combine(dt.date(), datetime.min.time()))
    return t + timedelta(days=1) if t < day0 - timedelta(hours=12) else t


def load_metric_timeslices(json_path: Path, metrics, day0: datetime, ipmap: Dict[str, str]) -> Dict:
    """1-s timeslices of `metrics` from aiperf's server_metrics_export.json (profiling phase only).

    The file is large (100s of MB): it is streamed line by line and only the wanted metric
    objects are parsed. Returns {metric: {node: [(t, count, sum)]}} summed over DP ranks."""
    want = {f'    "{m}": {{': m for m in metrics}
    out: Dict[str, Dict[str, list]] = {}
    in_metrics, cur, buf = False, None, []
    with open(json_path, "r", errors="replace") as f:
        for line in f:
            if not in_metrics:
                in_metrics = line.startswith('  "metrics": {')
                continue
            if cur is None:
                if line.startswith('  "'):
                    break          # next top-level key: the profiling metrics are over
                cur = want.get(line.rstrip("\n"))
                buf = ["{"] if cur else []
                continue
            if line.rstrip() in ("    }", "    },"):
                buf.append("}")
                try:
                    obj = json.loads("".join(buf))
                except ValueError:
                    obj = {}
                agg: Dict[Tuple[str, int], List[float]] = defaultdict(lambda: [0.0, 0.0])
                for s in obj.get("series", []):
                    ep = s.get("endpoint_url", "").split("//")[-1].split("/")[0]
                    for sl in s.get("timeslices") or []:
                        a = agg[(ep, sl["start_ns"])]
                        a[0] += sl.get("count", 0) or 0
                        a[1] += sl.get("sum", 0.0) or 0.0
                per: Dict[str, list] = defaultdict(list)
                for (ep, ns), (c, s_) in sorted(agg.items(), key=lambda x: x[0][1]):
                    per[ipmap.get(ep.split(":")[0], ep)].append((_epoch_to_atom(ns, day0), c, s_))
                out[cur] = dict(per)
                cur, buf = None, []
                if len(out) == len(want):
                    break
                continue
            buf.append(line)
    return out


def estimate_bytes(D: Dict) -> Dict:
    """Per decode arrival: suffix KV (prompt x the share the decode did not hold) + the whole state slot."""
    counts = D.get("cache_counts") or []
    reqs = sum(c[1] for c in counts)
    cached = sum(c[2] for c in counts)
    total = sum(c[3] for c in counts)
    slot = D.get("slot_bytes") or DEFAULT_STATE_SLOT_BYTES
    if total > 0:
        held = cached / total
        src = (f"decode [Cache Stats Interval] counters ({reqs} reqs, {total:,} prompt tokens, "
               f"{held:.1%} held on the decode)")
    elif D.get("cache_pools"):
        held = D["cache_pools"][-1][1] / 100.0
        src = f"decode [Cache Pools] paged-hit {held:.1%} (cumulative; no interval counters yet)"
    else:
        hits = [h for e in D["engine"].values() for h in e["hit"] if h == h]
        if hits:
            held = float(np.mean(hits)) / 100.0
            src = f"decode Engine prefix hit rate mean {held:.1%} (no cache counters yet)"
        else:
            held = 0.0
            src = "no decode cache counters yet: full prompt assumed (upper bound)"
    out = {"t": [], "tokens": [], "kv": [], "state": [], "bytes": [], "cum": [], "held": held, "src": src,
           "slot": slot, "counts": (reqs, cached, total)}
    cum = 0.0
    for ts, _rid, tok in D["arrivals"]:
        kv = tok * (1.0 - held) * KV_BYTES_PER_TOKEN
        cum += kv + slot
        out["t"].append(ts)
        out["tokens"].append(tok)
        out["kv"].append(kv)
        out["state"].append(slot)
        out["bytes"].append(kv + slot)
        out["cum"].append(cum)
    return out


def littles_law_wait(Ds: List[Dict], n_arrivals: int) -> Optional[float]:
    """Mean decode wait (admission + KV) per request = sum over engines of Waiting x cadence / arrivals.
    An estimate: Waiting is sampled at the stats cadence (~10 s) and idle windows are not logged."""
    if not n_arrivals:
        return None
    tot = 0.0
    for d in Ds:
        for e in d["engine"].values():
            ts = e["ts"]
            if len(ts) < 2:
                continue
            dt = float(np.median([(b - a).total_seconds() for a, b in zip(ts, ts[1:])]))
            tot += sum(e["waiting"]) * min(dt, 60.0)
    return tot / n_arrivals


def align_client(client: Dict, p_arr) -> Optional[Dict]:
    """Map monotonic client ns to the Atom clock by matching issue times to
    prefill arrivals, then pair each sample with a prefill request."""
    samples = [s for s in client["samples"].values() if "issued" in s]
    if not samples or not p_arr:
        return None
    samples.sort(key=lambda s: s["issued"])
    t0_ns = samples[0]["issued"]
    rel = np.array([(s["issued"] - t0_ns) / 1e9 for s in samples])
    arr_sorted = sorted(p_arr, key=lambda x: (x[0], x[1]))
    day0 = arr_sorted[0][0]
    arr_s = np.array([(a[0] - day0).total_seconds() for a in arr_sorted])
    probe = rel[: min(len(rel), 400)]
    best, best_score = None, -1
    for cand in np.unique(arr_s[: min(len(arr_s), 600)]):
        for off in (cand - 1.0, cand - 0.5, cand):
            x = probe + off
            lo = np.searchsorted(arr_s, x - 0.5)
            hi = np.searchsorted(arr_s, x + 2.5)
            score = int(np.sum(hi > lo))
            if score > best_score:
                best, best_score = off, score
    # Greedy pairing: each sample takes the first free prefill arrival in its window.
    used = np.zeros(len(arr_s), dtype=bool)
    pairs = {}
    for s, r in zip(samples, rel):
        x = r + best
        j = int(np.searchsorted(arr_s, x - 0.5))
        while j < len(arr_s) and arr_s[j] <= x + 2.5 and used[j]:
            j += 1
        if j < len(arr_s) and arr_s[j] <= x + 2.5:
            used[j] = True
            pairs[arr_sorted[j][1]] = s
    to_dt = lambda ns: day0 + timedelta(seconds=(ns - t0_ns) / 1e9 + best)  # noqa: E731
    return {"pairs": pairs, "to_dt": to_dt, "score": best_score, "n_probe": len(probe),
            "samples": samples}


def bin_counts(times: List[datetime], t0: datetime, t1: datetime, width: float,
               weights=None) -> Tuple[List[datetime], np.ndarray]:
    n = max(1, int(np.ceil((t1 - t0).total_seconds() / width)))
    acc = np.zeros(n)
    for i, t in enumerate(times):
        k = int((t - t0).total_seconds() // width)
        if 0 <= k < n:
            acc[k] += 1 if weights is None else weights[i]
    centers = [t0 + timedelta(seconds=(k + 0.5) * width) for k in range(n)]
    return centers, acc


def _pct(values, q) -> Optional[float]:
    return float(np.percentile(values, q)) if len(values) else None


def _active_mean(eng: Dict, key: str) -> Optional[float]:
    vals = [v for v, r, w in zip(eng[key], eng["running"], eng["waiting"]) if r > 0 or w > 0]
    return float(np.mean(vals)) if vals else None


def _integral(ts, vals) -> float:
    """Tokens from a rate series sampled at ts (rate holds over the prior gap)."""
    total = 0.0
    for a, b, v in zip(ts, ts[1:], vals[1:]):
        gap = (b - a).total_seconds()
        if gap < 60:
            total += v * gap
    return total


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def _note(ax, text, y=0.5):
    ax.text(0.5, y, text, ha="center", va="center", transform=ax.transAxes,
            fontsize=10, color=MUTED)


def _ylab(ax, text, color=None):
    ax.set_ylabel(text, fontsize=10, fontweight="bold", color=color or "#FFFFFF")
    if color:
        ax.tick_params(axis="y", colors=color)


def _legend(ax, others=(), loc="upper left", ncol=1, headroom=1.45):
    """Legend in the top band; stretch the y-range so it does not cover data."""
    if headroom and loc.startswith("upper"):
        for a in (ax, *others):
            if a.get_yscale() == "linear":
                lo, hi = a.get_ylim()
                a.set_ylim(lo, lo + (hi - lo) * headroom)
    h, l = ax.get_legend_handles_labels()
    for o in others:
        h2, l2 = o.get_legend_handles_labels()
        h, l = h + h2, l + l2
    if h:
        ax.legend(h, l, loc=loc, fontsize=8, framealpha=0.75, ncol=ncol)


def _grid(ax):
    ax.grid(True, alpha=0.3, linestyle="--")


def build(run_dir: Path, prefill_logs: List[str], decode_logs: List[str], router_log: Optional[str],
          client_events: Optional[str], out_png: Optional[str], label: str,
          server_metrics: Optional[str] = None, metrics_json: bool = True) -> int:
    Ps = []
    for prefill_log in prefill_logs:
        print(f"Parsing prefill: {prefill_log}")
        Ps.append(parse_server_log(prefill_log))
    Ds = []
    for decode_log in decode_logs:
        print(f"Parsing decode:  {decode_log}")
        Ds.append(parse_server_log(decode_log))
    if any(_primary(p) is None for p in Ps) or any(_primary(d) is None for d in Ds):
        print("ERROR: no 'Engine NNN:' stats lines in one of the server logs.")
        return 1
    n_pre = len(Ps)
    single_p = n_pre == 1
    P = Ps[0] if single_p else merge_prefills(Ps)   # aggregate prefill view
    pe = _primary(P)
    D = merge_decodes(Ds)          # aggregate view (arrivals, failures, backpressure, ...)
    de = _primary(D)
    n_dec = len(Ds)
    single = n_dec == 1
    dnames = [d["name"] for d in Ds]
    dcol = {i: (DECODE_C if single else DECODE_CS[i % len(DECODE_CS)]) for i in range(n_dec)}
    dlab = (lambda i, text: text if single else f"{dnames[i]} {text}")  # noqa: E731
    pnames = [p["name"] for p in Ps]
    pcol = {i: (PREFILL_C if single_p else PREFILL_CS[i % len(PREFILL_CS)]) for i in range(n_pre)}
    plab = (lambda i, text: text if single_p else f"{pnames[i]} {text}")  # noqa: E731

    state_mib = P["state_mib"] or D["state_mib"] or DEFAULT_STATE_MIB
    tp = P["tp"] or D["tp"] or DEFAULT_TP
    preq = prefill_requests(P)
    # Pair prefill requests with decode arrivals across all decodes (FIFO by input tokens).
    match_all = match_requests(P["arrivals"], D["arrivals"])
    match = {drid: prid for drid, prid in match_all.items()}
    same_id = sum(1 for (i, drid), prid in match_all.items() if drid == prid)
    B = estimate_bytes(D)

    # Time window: first request arrival .. last activity on either node.
    starts = [a[0] for a in P["arrivals"]] or pe["ts"]
    t_start = min(starts) - timedelta(seconds=30)
    ends = [a[0] for a in D["arrivals"]]
    for e in (pe, de):
        ends += [t for t, r, w in zip(e["ts"], e["running"], e["waiting"]) if r > 0 or w > 0]
    t_end = max(ends) + timedelta(seconds=30)
    span_s = (t_end - t_start).total_seconds()
    width = 60.0 if span_s <= 3 * 3600 else 300.0
    day0 = min(pe["ts"][0], de["ts"][0])

    # Measured P/D histograms (aiperf server metrics; absent until the client finishes).
    ipmap = node_ip_map(run_dir, Ds + Ps)
    K, TS = None, {}
    mcsv = find_server_metrics(run_dir, server_metrics)
    if mcsv:
        print(f"Parsing server metrics: {mcsv}")
        K = load_server_metrics(mcsv, ipmap)
        mjson = mcsv.with_suffix(".json")
        if K and metrics_json and mjson.is_file():
            print(f"Parsing timeslices:     {mjson}")
            TS = load_metric_timeslices(mjson, (KV_METRIC, QUEUE_METRIC), day0, ipmap)
    kv_stats = (K or {}).get("hist", {}).get(KV_METRIC, []) if K else []
    q_stats = [s for s in ((K or {}).get("hist", {}).get(QUEUE_METRIC, []) if K else [])
               if any(s["node"] == k["node"] for k in kv_stats)]
    wait_ll = littles_law_wait(Ds, len(D["arrivals"]))

    R = None
    if router_log:
        print(f"Parsing router:  {router_log}")
        R = parse_router_log(router_log, day0)
    C = None
    if client_events:
        print(f"Parsing client:  {client_events}")
        C = parse_client_events(client_events)
        C["align"] = align_client(C, P["arrivals"])

    # Conversation / turn per prefill request, when the client log has it.
    turn_of: Dict[int, int] = {}
    conv_of: Dict[int, str] = {}
    if C and C["align"]:
        for prid, s in C["align"]["pairs"].items():
            if s.get("turn") is not None:
                turn_of[prid] = s["turn"]
                conv_of[prid] = s["conv"]

    in_win = lambda t: t_start <= t <= t_end  # noqa: E731

    # ---- figure layout ----
    plt.style.use("dark_background")
    has_pin = bool(P["load_pin"])
    has_ce = bool(P["conv_evict"]) or bool(D["conv_evict"])
    has_route = (not single_p) or bool(R and R["routes"])
    n_time = 13 + int(has_pin) + int(has_ce) + int(has_route)
    fig = plt.figure(figsize=(17, 2.75 * n_time + 4.6))
    gs = fig.add_gridspec(n_time + 1, 3, height_ratios=[1] * n_time + [1.45],
                          hspace=0.42, wspace=0.28)
    axes = [fig.add_subplot(gs[0, :])]
    for i in range(1, n_time):
        axes.append(fig.add_subplot(gs[i, :], sharex=axes[0]))
    bottom = [fig.add_subplot(gs[n_time, j]) for j in range(3)]

    n_p, n_d = len(P["arrivals"]), len(D["arrivals"])
    n_fail = len(set(D["cons_fail"]) | set(D["recv_fail"]))
    dec_txt = f"decode {n_d} reqs" if single else f"{n_dec} decodes {n_d} reqs"
    pre_txt = f"prefill {n_p} reqs" if single_p else f"{n_pre} prefills {n_p} reqs"
    title = [f"Atom P/D — {label}", f"{span_s / 60:.0f} min",
             f"{pre_txt} / {dec_txt}",
             f"KV-transfer failures {n_fail}"]
    if kv_stats:
        nk = sum(s["n"] for s in kv_stats)
        title.append(f"KV load (measured, n={nk}) mean {sum(s['mean'] * s['n'] for s in kv_stats) / nk:.2f}s "
                     f"all ≤ {max(s['le_max'] for s in kv_stats):g}s")
    fig.suptitle("  |  ".join(title), fontsize=14 if single else 12, fontweight="bold", y=0.997)

    # --- 1. Prefill node throughput + queue ---
    ax = axes[0]
    for i, p in enumerate(Ps):
        e = _primary(p)
        ax.plot(e["ts"], e["prompt"], color=pcol[i], lw=0.9, alpha=0.35)
        ax.plot(e["ts"], smooth_data(e["prompt"]), color=pcol[i], lw=1.8,
                label=plab(i, "prompt tok/s (Engine line, smoothed)"))
    if not single_p:
        st_, sv_ = _smooth_sum([(_primary(p)["ts"], _primary(p)["prompt"]) for p in Ps])
        if len(st_):
            ax.plot(st_, smooth_data(list(sv_), 9), color="#FFFFFF", lw=1.4, label="sum over prefills")
    pt = [ts for ts, rows in P["prefill"] for _ in rows]
    pw = [new for ts, rows in P["prefill"] for _, _, new in rows]
    bc, bn = bin_counts(pt, t_start, t_end, width, pw)
    ax.step(bc, bn / width, where="mid", color=XFER_C, lw=1.2,
            label=f"new tokens computed /s ({width:.0f}s bins)")
    _ylab(ax, "Prefill node\ntokens/s" if single_p else "Prefill nodes\ntokens/s")
    _grid(ax)
    ax.set_ylim(bottom=0)
    ax2 = ax.twinx()
    for i, p in enumerate(Ps):
        e = _primary(p)
        ax2.plot(e["ts"], e["running"], color=OK_C if single_p else pcol[i], lw=1.1,
                 ls="-" if single_p else "--", label=plab(i, "running"))
        ax2.plot(e["ts"], e["waiting"], color=WARN_C if single_p else pcol[i], lw=1.1,
                 ls="-" if single_p else ":", label=plab(i, "waiting"))
    _ylab(ax2, "requests", "#DDDDDD")
    ax2.set_ylim(bottom=0)
    _legend(ax, [ax2], ncol=2 if single_p else 3)
    ax.set_title("Prefill node (kv_producer): throughput and queue" if single_p else
                 f"Prefill nodes (kv_producer, {n_pre}): throughput and queue per node", fontsize=10, loc="left")

    # --- 2. Decode node throughput + queue ---
    ax = axes[1]
    for i, d in enumerate(Ds):
        e = _primary(d)
        ax.plot(e["ts"], e["gen"], color=dcol[i], lw=0.9, alpha=0.35)
        ax.plot(e["ts"], smooth_data(e["gen"]), color=dcol[i], lw=1.8,
                label=dlab(i, "generation tok/s (smoothed)"))
    if not single:
        st_, sv_ = _smooth_sum([(_primary(d)["ts"], _primary(d)["gen"]) for d in Ds])
        if len(st_):
            ax.plot(st_, smooth_data(list(sv_), 9), color="#FFFFFF", lw=1.4, label="sum over decodes")
    _ylab(ax, "Decode node\ngen tokens/s" if single else "Decode nodes\ngen tokens/s")
    _grid(ax)
    ax.set_ylim(bottom=0)
    ax2 = ax.twinx()
    for i, d in enumerate(Ds):
        e = _primary(d)
        ax2.plot(e["ts"], e["running"], color=OK_C if single else dcol[i], lw=1.1,
                 ls="-" if single else "--", label=dlab(i, "running (decoding)"))
        ax2.plot(e["ts"], e["waiting"], color=WARN_C if single else dcol[i], lw=1.1,
                 ls="-" if single else ":", label=dlab(i, "waiting (incl. parked for KV)"))
    _ylab(ax2, "requests", "#DDDDDD")
    ax2.set_ylim(bottom=0)
    if D["mtp"]["al"]:
        mtp_txt = f"MTP acceptance length mean {np.mean(D['mtp']['al']):.2f} tok/fwd" if single else \
            "MTP acceptance length mean " + ", ".join(
                f"{dnames[i]} {np.mean(d['mtp']['al']):.2f}" for i, d in enumerate(Ds) if d["mtp"]["al"]) + " tok/fwd"
        ax.text(0.99, 0.95, mtp_txt, transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED)
    _legend(ax, [ax2], ncol=3)
    ax.set_title("Decode node (kv_consumer): throughput and queue" if single else
                 "Decode nodes (kv_consumer): throughput per decode (dashed running, dotted waiting) and sum",
                 fontsize=10, loc="left")

    # --- 3. Request flow per minute + failure events ---
    ax = axes[2]
    per = 60.0 / width
    if single_p:
        flows = [([a[0] for a in P["arrivals"]], PREFILL_C, "prefill arrivals", 1.4, "-")]
    else:
        flows = [([a[0] for a in P["arrivals"]], PREFILL_C, "prefill arrivals, all prefills", 1.0, "--")]
        flows += [([a[0] for a in p["arrivals"]], pcol[i], f"{pnames[i]} arrivals", 1.2, "-")
                  for i, p in enumerate(Ps)]
    if single:
        flows.append(([a[0] for a in D["arrivals"]], DECODE_C, "decode arrivals (prefill handed off)", 1.4, "-"))
    else:
        flows.append(([a[0] for a in D["arrivals"]], "#FFFFFF", "decode arrivals, all decodes", 1.0, "--"))
        flows += [([a[0] for a in d["arrivals"]], dcol[i], f"{dnames[i]} arrivals", 1.2, "-")
                  for i, d in enumerate(Ds)]
    for times, color, lab, lw_, ls_ in flows:
        c, n = bin_counts(times, t_start, t_end, width)
        ax.step(c, n * per, where="mid", color=color, lw=lw_, ls=ls_, label=lab)
    if R and R["finish"]:
        ok = [t for t, s in zip(R["finish"], R["status"]) if s < 400 and in_win(t)]
        c, n = bin_counts(ok, t_start, t_end, width)
        ax.step(c, n * per, where="mid", color=OK_C, lw=1.0, ls="--", label="router 2xx completions")
    _ylab(ax, "requests / min")
    _grid(ax)
    ax.set_ylim(bottom=0)
    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, ymax * 1.95)
    ev = [
        (sorted(P["prod_fail"].values()), FAIL_C, "x", "producer transfer failed"),
        (sorted(D["recv_fail"].values()), WARN_C, "v", "decode KV receive failed (abort)"),
        (P["sync_timeout"], "#FFFFFF", "|", "Mooncake sync timeout (per rank)"),
    ]
    for i, (times, color, mk, lab) in enumerate(ev):
        times = [t for t in times if in_win(t)]
        if times:
            ax.scatter(times, [ymax * (1.08 + 0.1 * i)] * len(times), color=color, marker=mk,
                       s=28, lw=1.2, label=f"{lab} (n={len(times)})", zorder=5)
    if R:
        bad = [t for t, s in zip(R["finish"], R["status"]) if s >= 400 and in_win(t)]
        if bad:
            ax.scatter(bad, [ymax * 1.38] * len(bad), color="#A78BFA", marker="|", s=28,
                       label=f"router 4xx/5xx (n={len(bad)})", zorder=5)
    _legend(ax, ncol=4, headroom=None)
    ax.set_title("Request flow and transfer failure events", fontsize=10, loc="left")

    # --- 4. Decode receive backlog ---
    ax = axes[3]
    bp = D["backpressure"]
    if bp:
        for i, d in enumerate(Ds):
            bpi = d["backpressure"]
            if not bpi:
                continue
            bts = [b[0] for b in bpi]
            ax.plot(bts, [b[1] for b in bpi], color=XFER_C if single else dcol[i], lw=1.4,
                    label=dlab(i, "parked (awaiting remote KV)"))
            ax.plot(bts, [b[4] for b in bpi], color=dcol[i], lw=1.0, ls="--",
                    label=dlab(i, f"resident (running+parked) of max {bpi[-1][5]}"))
            ax.plot(bts, [b[3] for b in bpi], color=OK_C if single else dcol[i], lw=1.0,
                    ls="-" if single else ":", label=dlab(i, "running"))
    else:
        _note(ax, "no 'PD backpressure' lines (decode never parked a request)")
    _ylab(ax, "decode requests")
    _grid(ax)
    ax.set_ylim(bottom=0)
    ax2 = ax.twinx()
    st = [t for t in D["stalls"].values() if in_win(t)]
    if st:
        c, n = bin_counts(st, t_start, t_end, width)
        ax2.bar(c, n, width=width / 86400 * 0.8, color=FAIL_C, alpha=0.22,
                label=f"reqs still waiting 30s after KV request (n={len(D['stalls'])})")
    _ylab(ax2, f"stalls >30s\nper {width:.0f}s", FAIL_C)
    ax2.set_ylim(bottom=0)
    _legend(ax, [ax2], ncol=2)
    ax.set_title("Decode KV-receive backlog ('PD backpressure', '[CONSUMER] ... has waited 30s')",
                 fontsize=10, loc="left")

    # --- 5. KV transfer time (measured) ---
    ax = axes[4]
    kv_ts = TS.get(KV_METRIC, {})
    q_ts = TS.get(QUEUE_METRIC, {})
    node_col = {d["name"]: dcol[i] for i, d in enumerate(Ds)}
    if kv_ts:
        ax2 = ax.twinx()
        for j, (node, rows) in enumerate(sorted(kv_ts.items())):
            col = node_col.get(node, DECODE_CS[j % len(DECODE_CS)])
            t_ = [r[0] for r in rows]
            c, n = bin_counts(t_, t_start, t_end, width, [r[1] for r in rows])
            _, s = bin_counts(t_, t_start, t_end, width, [r[2] for r in rows])
            ok = n > 0
            ax.plot(np.array(c)[ok], s[ok] / n[ok], color=XFER_C if len(kv_ts) == 1 else col, lw=1.6,
                    marker="o", ms=2.5, label=f"{node}: mean KV load per {width:.0f}s bin")
            ax2.step(c, n * per, where="mid", color=col, lw=0.9, alpha=0.5,
                     label=f"{node}: KV loads / min")
            if node in q_ts:
                qr = q_ts[node]
                _, qn = bin_counts([r[0] for r in qr], t_start, t_end, width, [r[1] for r in qr])
                _, qs = bin_counts([r[0] for r in qr], t_start, t_end, width, [r[2] for r in qr])
                qok = qn > 0
                ax.plot(np.array(c)[qok], qs[qok] / qn[qok], color=col, lw=1.0, ls="--",
                        label=f"{node}: mean decode queue (receipt → first forward, incl. KV)")
        _ylab(ax2, "KV loads / min", MUTED)
        ax2.set_ylim(bottom=0)
        others = [ax2]
    else:
        others = []
        if kv_stats:
            for j, s in enumerate(kv_stats):
                col = node_col.get(s["node"], DECODE_CS[j % len(DECODE_CS)])
                ax.axhline(s["p50"], color=col, lw=1.4, label=f"{s['node']} KV load p50 (run-wide)")
                ax.axhline(s["p99"], color=col, lw=1.0, ls="--", label=f"{s['node']} KV load p99 (run-wide)")
            _note(ax, "server_metrics_export.json (timeslices) not read: run-wide values only", y=0.85)
        else:
            msg = ("KV transfer time not measured yet: no results/**/server_metrics_export.csv "
                   "(aiperf writes it when the client finishes).\n"
                   "The FIFO 'arrival → landed' estimate was removed (sampling-biased).")
            if wait_ll is not None:
                msg += (f"\nEstimate from Engine Waiting counts (Little's law): mean decode wait "
                        f"(admission + KV) ≈ {wait_ll:.2f} s per request")
            _note(ax, msg)
    st = [t for t in D["stalls"].values() if in_win(t)]
    if st:
        ax.scatter(st, [0.0] * len(st), marker="|", color=FAIL_C, s=40,
                   label=f"[CONSUMER] still waiting 30s after KV request (n={len(st)})")
    fails = [(t, (t - a).total_seconds()) for rid, t in D["recv_fail"].items()
             for a in [next((x[0] for x in D["arrivals"] if x[1] == rid), None)] if a]  # rid = (decode, id)
    if fails:
        ax.scatter([f[0] for f in fails], [f[1] for f in fails], marker="x", color=FAIL_C, s=30,
                   label=f"failed: arrival → abort (n={len(fails)})", zorder=5)
    if kv_stats:
        txt = "\n".join(f"{s['node']}: n={s['n']} mean {s['mean']:.3f}s; {s['shares']}" for s in kv_stats)
        ax.text(0.99, 0.95, txt, transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED,
                bbox=dict(fc="#111111", ec="none", alpha=0.8))
    _ylab(ax, "seconds\n(measured)" if kv_stats else "seconds")
    _grid(ax)
    ax.set_ylim(bottom=0)
    if ax.get_legend_handles_labels()[0]:
        _legend(ax, others, ncol=2)
    ax.set_title("KV transfer time on decode — measured `atom:pd_kv_transfer_seconds` (park → all PP stages done; "
                 "aiperf server metrics, scraped decode ranks only)", fontsize=10, loc="left")

    # --- 6. Bytes moved (suffix-only estimate) ---
    ax = axes[5]
    if B["bytes"]:
        c, n = bin_counts(B["t"], t_start, t_end, width, B["bytes"])
        _, nk = bin_counts(B["t"], t_start, t_end, width, B["kv"])
        ax.step(c, n / width / 1e9, where="mid", color=XFER_C, lw=1.5,
                label=f"est. GB/s at decode arrival ({width:.0f}s bins): suffix KV + state")
        ax.step(c, nk / width / 1e9, where="mid", color=DECODE_C, lw=1.0, ls="--", label="of which suffix KV")
        ax.set_ylim(bottom=0)
        ax2 = ax.twinx()
        ax2.plot(B["t"], np.array(B["cum"]) / 1e9, color="#A78BFA", lw=1.4, label="cumulative GB (est.)")
        _ylab(ax2, "cumulative GB", "#A78BFA")
        ax2.set_ylim(bottom=0)
        ax.text(0.99, 0.55, f"per req: tokens × (1 − {B['held']:.1%} held) × {KV_BYTES_PER_TOKEN:,} B "
                f"({MLA_LAYERS} MLA × {MLA_BYTES_PER_TOKEN_LAYER} + {INDEX_LAYERS} idx × "
                f"{INDEX_BYTES_PER_TOKEN_LAYER}) + state slot {B['slot'] / 2**20:.0f} MiB\nheld share: {B['src']}",
                transform=ax.transAxes, bbox=dict(fc="#111111", ec="none", alpha=0.8), ha="right", va="center",
                fontsize=8, color=MUTED)
        _legend(ax, [ax2], ncol=3)
    else:
        _note(ax, "no decode arrivals")
    _ylab(ax, "moved\nGB/s (est.)")
    _grid(ax)
    ax.set_title("Bytes moved prefill → decode (estimate: suffix the decode lacks + whole KDA/ring state slot)",
                 fontsize=10, loc="left")

    # --- 7. KV utilization ---
    ax = axes[6]
    for i, p in enumerate(Ps):
        e = _primary(p)
        ax.plot(e["ts"], e["kv"], color=pcol[i], lw=1.3, label=plab(i, "GPU KV usage") if not single_p else "prefill GPU KV usage")
    for i, d in enumerate(Ds):
        e = _primary(d)
        ax.plot(e["ts"], e["kv"], color=dcol[i], lw=1.3, label=dlab(i, "GPU KV usage") if not single else "decode GPU KV usage")
        bpi = d["backpressure"]
        if bpi:
            ax.plot([b[0] for b in bpi], [100 * b[6] for b in bpi], color=dcol[i], lw=1.0, ls=":",
                    label=dlab(i, "kv_usage (backpressure)") if not single else "decode kv_usage (backpressure)")
            ax.plot([b[0] for b in bpi], [100 * b[4] / b[5] for b in bpi], color=XFER_C if single else dcol[i],
                    lw=1.0, ls="--", label=dlab(i, "resident / max_num_seqs") if not single else "decode resident / max_num_seqs")
    for d, color, who in [(p, pcol[i], pnames[i] if not single_p else "prefill") for i, p in enumerate(Ps)] + \
            [(d, dcol[i], dnames[i] if not single else "decode") for i, d in enumerate(Ds)]:
        sp = d["state_pool"]
        if sp["ts"]:
            ax.plot(sp["ts"], sp["used_pct"], color=color, lw=1.0, ls="-.", marker=".", ms=4,
                    label=f"{who} KDA state pool used")
    ax.axhline(90, color="yellow", ls="--", lw=1, alpha=0.5)
    ax.set_ylim(0, 150)
    ax.set_yticks([0, 25, 50, 75, 100])
    _ylab(ax, "usage (%)")
    _grid(ax)
    _legend(ax, ncol=3, headroom=None)
    ax.set_title("KV / state cache utilization", fontsize=10, loc="left")

    # --- 8. LMCache CPU offload (prefill) ---
    ax = axes[7]
    ls_ = P["lmc_store"]
    if ls_:
        lt = [x[0] for x in ls_]
        c, n = bin_counts(lt, t_start, t_end, width, [x[2] for x in ls_])
        ax.step(c, n / width * 1e3, where="mid", color=OK_C, lw=1.5,
                label=f"stored MB/s, all ranks ({width:.0f}s bins)")
        _ylab(ax, "LMCache store\nMB/s")
        ax.set_ylim(bottom=0)
        ax2 = ax.twinx()
        if single_p:
            ax2.plot(lt, np.cumsum([x[2] for x in ls_]), color="#A78BFA", lw=1.3, label="cumulative GB stored")
        else:
            for i, p in enumerate(Ps):
                if p["lmc_store"]:
                    ax2.plot([x[0] for x in p["lmc_store"]], np.cumsum([x[2] for x in p["lmc_store"]]),
                             color=pcol[i], lw=1.3, ls="--", label=f"{pnames[i]} cumulative GB stored")
        _ylab(ax2, "cumulative GB", "#A78BFA")
        ax2.set_ylim(bottom=0)
        ab = [t for t, _ in P["abandoned"] if in_win(t)]
        if ab:
            ax.scatter(ab, [ax.get_ylim()[1] * 1.05] * len(ab), marker="x", color=FAIL_C, s=26,
                       label=f"abandoned offload saves (lines={len(ab)})", zorder=5)
        cost = [x[3] for x in ls_]
        ax.text(0.99, 0.05, f"per-save cost p50 {np.median(cost):.0f} ms, p90 {_pct(cost, 90):.0f} ms; "
                f"{len(ls_)} rank-saves", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, color=MUTED)
        _legend(ax, [ax2], ncol=3)
    else:
        _note(ax, "no LMCache 'Stored ... tokens' lines in the prefill log (offload off?)")
        _ylab(ax, "LMCache store")
    _grid(ax)
    ax.set_title("Prefill LMCache CPU offload (store volume" + ("" if single_p else ", all prefills") + ")",
                 fontsize=10, loc="left")

    # --- 9. Input tokens per request (context growth) ---
    ax = axes[8]
    arr_sorted = sorted(P["arrivals"])
    at = [a[0] for a in arr_sorted]
    av = [a[2] for a in arr_sorted]
    if turn_of:
        tv = [turn_of.get(a[1], np.nan) for a in arr_sorted]
        sc = ax.scatter(at, av, c=tv, s=7, cmap="viridis", alpha=0.75)
        cb = fig.colorbar(sc, ax=ax, pad=0.005, fraction=0.02)
        cb.set_label("turn", fontsize=8)
    else:
        ax.scatter(at, av, s=5, color=PREFILL_C, alpha=0.45, label="input tokens per request")
    if av:
        ax.plot(at, smooth_data(av, 51), color="#FFFFFF", lw=1.5, label="rolling mean (51 reqs)")
        if max(av) / max(1, min(av)) > 50:
            ax.set_yscale("log")
    _ylab(ax, "input tokens\nper request")
    _grid(ax)
    _legend(ax)
    ax.set_title("Prefill input length per request ('Request N arrived, input tokens')"
                 + (" — colour = conversation turn" if turn_of else ""), fontsize=10, loc="left")

    # --- 10. Computed vs cached prefill tokens ---
    ax = axes[9]
    first = [(r["first_sched"], r["cached"] or 0, r["tokens"]) for r in preq.values() if r["first_sched"]]
    if first:
        t_, cached_, total_ = zip(*first)
        c, cached_b = bin_counts(list(t_), t_start, t_end, width, list(cached_))
        _, new_b = bin_counts(pt, t_start, t_end, width, pw)
        k = 1e3
        ax.bar(c, new_b / k, width=width / 86400 * 0.9, color=XFER_C, alpha=0.8, label="new tokens computed")
        ax.bar(c, cached_b / k, bottom=new_b / k, width=width / 86400 * 0.9, color=OK_C, alpha=0.8,
               label="prefix-cached at first schedule ('done' > 0)")
        _ylab(ax, f"k tokens\nper {width:.0f}s")
    _grid(ax)
    ax2 = ax.twinx()
    for i, p in enumerate(Ps):
        e = _primary(p)
        ax2.plot(e["ts"], e["hit"], color=pcol[i], lw=1.0, label=plab(i, "prefix hit rate %") if not single_p else "prefill prefix hit rate %")
    op = P["offload_perf"]
    if len(op) >= 2:
        ts_, ratio = [], []
        for (a_t, a), (b_t, b) in zip(op, op[1:]):
            dp = b.get("lookup_prompt_tokens", 0) - a.get("lookup_prompt_tokens", 0)
            dh = b.get("lookup_hit_tokens", 0) - a.get("lookup_hit_tokens", 0)
            if dp > 0:
                ts_.append(b_t)
                ratio.append(100.0 * dh / dp)
        if ts_:
            ax2.plot(ts_, ratio, color="#A78BFA", lw=1.2, marker="o", ms=3,
                     label="LMCache lookup hit % ([OFFLOAD-PERF] delta)")
    _ylab(ax2, "hit rate (%)", "#DDDDDD")
    ax2.set_ylim(0, 150)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    _legend(ax, [ax2], ncol=2, headroom=None)
    ax.set_title("Prefill work: computed vs cached tokens", fontsize=10, loc="left")

    # --- 10b. Prefill [Cache Pool] retained-cache / evictions ---
    ax = axes[10]
    # per-prefill [Cache Pool] retained-cache (blocks still holding a reusable prefix) and blocks evicted per log interval;
    # retained-cache -> 0 leads the prefix-hit collapse (prefill cliff), so it sits right under the hit-rate panel.
    ax2 = ax.twinx()
    drew_cp = False
    for i, p in enumerate(Ps):
        cp = p["cache_pool"]
        rows = [(t, r, ev) for t, r, ev in zip(cp["ts"], cp["retained"], cp["evicted"]) if in_win(t)]
        if not rows:
            continue
        drew_cp = True
        t_, r_, ev_ = zip(*rows)
        ax.plot(t_, r_, color=pcol[i], lw=1.6, label=plab(i, "retained-cache (blocks)") if not single_p else "prefill retained-cache (blocks)")
        ax2.plot(t_, ev_, color=pcol[i], lw=1.0, ls=":", drawstyle="steps-post",
                 label=plab(i, "evicted this interval (blocks)") if not single_p else "prefill evicted this interval (blocks)")
        e = _primary(p)
        hz = [(t, h) for t, h in zip(e["ts"], e["hit"]) if in_win(t) and not np.isnan(h)]
        if hz:
            ht, hh = zip(*hz)
            ax2.plot(ht, hh, color=pcol[i], lw=0.8, alpha=0.55, ls="--",
                     label=plab(i, "prefix hit % (right, 0-100 scale)") if not single_p else "prefill prefix hit % (right, 0-100 scale)")
    if drew_cp:
        _ylab(ax, "retained-cache\n(blocks)")
        ax.set_ylim(bottom=0)
        hi = max(1.0, max((max(p["cache_pool"]["evicted"]) for p in Ps if p["cache_pool"]["evicted"]), default=1.0))
        ax2.set_ylim(0, max(100.0, hi) * 1.05)
        _ylab(ax2, "evicted / interval (blocks)\nhit % dashed", "#DDDDDD")
        _legend(ax, [ax2], ncol=3)
    else:
        _note(ax, "no '[Cache Pool] ... retained-cache' lines in the prefill log(s)")
    _grid(ax)
    ax.set_title("Prefill [Cache Pool]: retained-cache (leading indicator; 0 = prefix pool exhausted) and evictions per interval",
                 fontsize=10, loc="left")

    # --- 11. Decode cache hits (MLA paged vs KDA state) ---
    ax = axes[11]
    drew = False
    for i, d in enumerate(Ds):
        e = _primary(d)
        de_ts = [t for t, h in zip(e["ts"], e["hit"]) if in_win(t)]
        de_hit = [h for t, h in zip(e["ts"], e["hit"]) if in_win(t)]
        if de_ts:
            ax.plot(de_ts, de_hit, color=dcol[i], lw=1.3,
                    label="decode prefix hit rate % (Engine line)" if single else f"{dnames[i]} prefix hit rate % (Engine line)")
            drew = True
        cpi = [c for c in d["cache_pools"] if in_win(c[0])]
        if cpi:
            t_ = [c[0] for c in cpi]
            if single:
                ax.plot(t_, [c[1] for c in cpi], color=OK_C, lw=1.2, marker="o", ms=4,
                        label="decode paged-hit % (MLA blocks, [Cache Pools] cumulative)")
                ax.plot(t_, [c[2] for c in cpi], color=FAIL_C, lw=1.6, ls="--", marker="s", ms=6,
                        zorder=5, label="decode state-hit % (KDA state)")
                ax.plot(t_, [c[4] for c in cpi], color="#FFFFFF", lw=2.0, marker="D", ms=4,
                        label="decode combined hit % (paged AND state)")
            else:
                ax.plot(t_, [c[2] for c in cpi], color=dcol[i], lw=1.2, ls="--", marker="s", ms=5,
                        label=f"{dnames[i]} state-hit % (KDA state)")
                ax.plot(t_, [c[4] for c in cpi], color=dcol[i], lw=2.0, marker="D", ms=4,
                        label=f"{dnames[i]} combined hit % (paged AND state)")
            drew = True
        cii = [c for c in d["cache_interval"] if in_win(c[0])]
        if cii:
            ax.plot([c[0] for c in cii], [c[3] for c in cii], color=WARN_C if single else dcol[i], lw=0,
                    marker="x", ms=7, label=dlab(i, "lost-to-checkpoint % ([Cache Stats Interval])")
                    if not single else "decode lost-to-checkpoint % ([Cache Stats Interval])")
            drew = True
    cp = [c for c in D["cache_pools"] if in_win(c[0])]
    for i, p in enumerate(Ps):
        pcp = [c for c in p["cache_pools"] if in_win(c[0])]
        if pcp:
            ax.plot([c[0] for c in pcp], [c[4] for c in pcp], color=pcol[i], lw=1.0, ls="--",
                    alpha=0.7, label=plab(i, "combined hit % (reference)") if not single_p else "prefill combined hit % (reference)")
    if drew:
        ax.set_ylim(-5, 150 if single else 210)
        ax.set_yticks([0, 25, 50, 75, 100])
        _ylab(ax, "decode cache\nhit rate (%)")
        _legend(ax, ncol=2 if single else 3, headroom=None)
    else:
        _note(ax, "no decode cache-hit lines in the decode log")
    _grid(ax)
    title11 = "Decode cache hits: MLA paged blocks vs KDA state (a hit needs both)"
    if cp and single:
        title11 += (f" — last: paged {cp[-1][1]:.1f}%, state {cp[-1][2]:.1f}%, "
                    f"combined {cp[-1][4]:.1f}%")
    elif cp:
        title11 += " — last combined: " + ", ".join(
            f"{dnames[i]} {d['cache_pools'][-1][4]:.1f}%" for i, d in enumerate(Ds) if d["cache_pools"])
    ax.set_title(title11, fontsize=10, loc="left")

    # --- 12. End-to-end latency (router / client) ---
    ax = axes[12]
    drew = False
    if C and C["align"]:
        to_dt = C["align"]["to_dt"]
        ttft = [(to_dt(s["recv_first"]), (s["recv_first"] - s["issued"]) / 1e9)
                for s in C["align"]["samples"] if "recv_first" in s]
        e2e = [(to_dt(s["complete"]), (s["complete"] - s["issued"]) / 1e9)
               for s in C["align"]["samples"] if "complete" in s]
        if ttft:
            ax.scatter(*zip(*ttft), s=5, color=XFER_C, alpha=0.5, label="client TTFT (s)")
            drew = True
        if e2e:
            ax.scatter(*zip(*e2e), s=5, color=DECODE_C, alpha=0.35, label="client E2E (s)")
            drew = True
    if R and R["finish"]:
        okr = [(t, l) for t, l, s in zip(R["finish"], R["latency_s"], R["status"]) if s < 400 and in_win(t)]
        if okr:
            ax.scatter(*zip(*okr), s=5, color=OK_C if drew else DECODE_C, alpha=0.35,
                       label="router E2E latency per request (s)")
            okr.sort()
            ax.plot([o[0] for o in okr], smooth_data([o[1] for o in okr], 25), color="#FFFFFF",
                    lw=1.5, label="router E2E rolling mean (25)")
            drew = True
    if not drew:
        _note(ax, "no router log and no client events.jsonl: no per-request latency")
    _ylab(ax, "latency (s)")
    _grid(ax)
    ax.set_ylim(bottom=0)
    _legend(ax, ncol=3)
    ax.set_title("Per-request latency seen by the router"
                 + (" / client (TTFT, E2E)" if C and C["align"] else ""), fontsize=10, loc="left")

    # --- 13. Routing decisions (N prefills / router route samples): session-affinity audit ---
    k = 13
    route_branch = defaultdict(int)
    if has_route:
        ax = axes[k]
        k += 1
        routes = [r for r in (R["routes"] if R else []) if in_win(r[0])]
        per = 60.0 / width
        if routes:
            workers = sorted({(r[1], r[4]) for r in routes}, key=lambda w: (w[0] != "prefill", w[1]))
            n_pw = sum(1 for w in workers if w[0] == "prefill")
            for j, (pool, url) in enumerate(workers):
                times = [r[0] for r in routes if r[1] == pool and r[4] == url]
                c, n = bin_counts(times, t_start, t_end, width)
                idx = j if pool == "prefill" else j - n_pw
                color = (PREFILL_CS if pool == "prefill" else DECODE_CS)[idx % 6]
                ax.step(c, n * per, where="mid", color=color, lw=1.3, ls="-" if pool == "prefill" else "--",
                        label=f"{pool} -> {url.split('//')[-1]} ({len(times)})")
            for r in routes:
                route_branch[(r[1], r[3])] += 1
            pol = sorted({(r[1], r[2]) for r in routes})
            txt = "sampled `mesh::route` decisions; policy: " + ", ".join(f"{p_}={q}" for p_, q in pol) + "\n" + \
                "branch: " + ", ".join(f"{p_} {b}={n}" for (p_, b), n in sorted(route_branch.items()))
            ax.text(0.99, 0.95, txt, transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED,
                    bbox=dict(fc="#111111", ec="none", alpha=0.8))
            _ylab(ax, "sampled routes\n/ min")
        else:
            _note(ax, "no sampled `mesh::route` lines in the router log (--route-log-sample-rate 0?)", y=0.7)
            _ylab(ax, "routes / min")
        if not single_p:
            ax2 = ax.twinx()
            tot_c, tot_n = bin_counts([a[0] for a in P["arrivals"]], t_start, t_end, width)
            for i, p in enumerate(Ps):
                c, n = bin_counts([a[0] for a in p["arrivals"]], t_start, t_end, width)
                share = np.where(tot_n > 0, 100.0 * n / np.maximum(tot_n, 1), np.nan)
                ax2.plot(c, share, color=pcol[i], lw=1.0, ls=":", label=f"{pnames[i]} share of prefill arrivals %")
            ax2.axhline(100.0 / n_pre, color="#FFFFFF", ls=":", lw=0.8, alpha=0.5)
            ax2.set_ylim(0, 150)
            ax2.set_yticks([0, 25, 50, 75, 100])
            _ylab(ax2, "share (%)", "#DDDDDD")
            _legend(ax, [ax2], ncol=3, headroom=None)
        else:
            _legend(ax, ncol=3, headroom=None)
        ax.set_ylim(bottom=0)
        if routes:
            ax.set_ylim(0, ax.get_ylim()[1] * 1.6)
        _grid(ax)
        shares = ", ".join(f"{pnames[i]} {100 * len(p['arrivals']) / max(1, n_p):.1f}%" for i, p in enumerate(Ps))
        ax.set_title("Router routing decisions (sampled) and prefill request share" +
                     ("" if single_p else f" — arrivals: {shares}"), fontsize=10, loc="left")

    # --- 14/15. Optional: prefill load-pin (patch 0110), [CONV-EVICT] (patch 0111) ---
    if has_pin:
        ax = axes[k]
        k += 1
        lp = P["load_pin"]
        lt = [r[0] for r in lp]
        ax.plot(lt, [r[1] for r in lp], color=PREFILL_C, lw=1.3,
                label=f"pinned_blocks (pool {lp[-1][3]}, cap {lp[-1][5]:.2f} = {lp[-1][5] * lp[-1][3]:.0f})")
        ax.axhline(lp[-1][5] * lp[-1][3], color="yellow", ls="--", lw=1, alpha=0.5)
        _ylab(ax, "pinned blocks")
        ax.set_ylim(0, max(lp[-1][5] * lp[-1][3] * 1.1, max(r[1] for r in lp) * 1.1, 1))
        _grid(ax)
        ax2 = ax.twinx()
        ax2.plot(lt, [r[4] for r in lp], color=XFER_C, lw=1.1, label="parked_loads")
        ax2.step(lt, [r[6] for r in lp], where="post", color=FAIL_C, lw=1.0, ls=":",
                 label=f"deferred per interval (total {lp[-1][7]})")
        _ylab(ax2, "loads", "#DDDDDD")
        ax2.set_ylim(bottom=0)
        _legend(ax, [ax2], ncol=3)
        ax.set_title(f"Prefill load-pin (patch 0110): peak pinned {max(r[1] for r in lp)} "
                     f"({max(r[2] for r in lp):.1f}% of pool), peak parked {max(r[4] for r in lp)}",
                     fontsize=10, loc="left")
    if has_ce:
        ax = axes[k]
        k += 1
        keys = (("notices", "#FFFFFF", "-"), ("marked_dead", FAIL_C, "-"), ("cancelled", WARN_C, "--"),
                ("drained_chains", OK_C, "-"), ("tracked_chains", "#A78BFA", ":"))
        srcs = [(pnames[i] if not single_p else "prefill", p) for i, p in enumerate(Ps) if p["conv_evict"]] + \
            [(dnames[i], d) for i, d in enumerate(Ds) if d["conv_evict"]]
        cum_txt = []
        for who, d in srcs:
            if not d["conv_evict"]:
                continue
            ce = d["conv_evict"]
            t_ = [r[0] for r in ce]
            for key, col, ls_ in keys:
                v = [r[1].get(key, 0) for r in ce]
                if any(v):
                    ax.plot(t_, v, color=col, lw=1.1, ls=ls_, label=f"{who} {key}/interval")
            cum_txt.append(f"{who} cumulative: " + " ".join(f"{k_}={v_}" for k_, v_ in ce[-1][2].items()))
        ax.set_yscale("symlog", linthresh=10)
        top = max([max(r[1].values() or [0]) for _, d in srcs for r in d["conv_evict"]] + [10])
        ax.set_ylim(0, top * 30)
        _ylab(ax, "count / interval")
        _grid(ax)
        ax.text(0.99, 0.04, "\n".join(cum_txt), transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, color=MUTED)
        _legend(ax, ncol=4, headroom=None)
        ax.set_title("Conversation-aware eviction (patch 0111): [CONV-EVICT] per-interval counters",
                     fontsize=10, loc="left")

    # shared time axis
    axes[0].set_xlim(t_start, t_end)
    loc = mdates.AutoDateLocator(minticks=8, maxticks=20)
    axes[-1].xaxis.set_major_locator(loc)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    for a in axes[:-1]:
        a.tick_params(axis="x", labelbottom=False)
    axes[-1].set_xlabel("UTC time (HH:MM), all nodes", fontsize=11, fontweight="bold")

    # --- bottom row ---
    ax = bottom[0]
    if av:
        newtok = [r["new"] for r in preq.values() if r["first_sched"]]
        bins = np.linspace(0, max(av) * 1.02, 40)
        ax.hist(av, bins=bins, color=PREFILL_C, alpha=0.7, label=f"input tokens (n={len(av)})")
        ax.hist(newtok, bins=bins, color=XFER_C, alpha=0.6, label="new tokens computed")
        ax.axvline(np.median(av), color="#FFFFFF", ls="--", lw=1, label=f"input p50 {np.median(av):.0f}")
        ax.legend(fontsize=8)
    ax.set_xlabel("tokens per request", fontsize=9)
    ax.set_ylabel("requests", fontsize=9)
    ax.set_title("Input vs computed tokens per request", fontsize=10)
    _grid(ax)

    ax = bottom[1]
    if kv_stats:
        for j, s in enumerate(kv_stats):
            col = node_col.get(s["node"], DECODE_CS[j % len(DECODE_CS)])
            b = [(le, c) for le, c in s["buckets"] if le != float("inf")]
            prev, edges, frac = 0.0, [], []
            for le, c in b:
                edges.append(le)
                frac.append(100.0 * (c - prev) / s["n"])
                prev = c
            labels = [f"≤{le:g}" for le in edges]
            keep = [k for k, v in enumerate(frac) if v > 0 or (0 < k < len(frac) - 1 and (frac[k - 1] > 0 or frac[k + 1] > 0))]
            x = np.arange(len(keep)) + 0.4 * j / max(1, len(kv_stats))
            ax.bar(x, [frac[k] for k in keep], width=0.8 / max(1, len(kv_stats)), color=col, alpha=0.8,
                   label=f"{s['node']} (n={s['n']})")
            ax.set_xticks(np.arange(len(keep)))
            ax.set_xticklabels([labels[k] for k in keep], fontsize=8)
        ax.set_xlabel("KV load time bucket (s)", fontsize=9)
        ax.set_ylabel("% of transfers", fontsize=9)
        ax.set_title("Measured KV load time distribution", fontsize=10)
        ax.legend(fontsize=8)
    elif B["bytes"]:
        ax.hist(np.array(B["bytes"]) / 2**20, bins=40, color=XFER_C, alpha=0.75,
                label=f"suffix KV + {B['slot'] / 2**20:.0f} MiB state (n={len(B['bytes'])})")
        ax.set_xlabel("est. bytes per request (MiB)", fontsize=9)
        ax.set_ylabel("requests", fontsize=9)
        ax.set_title("Transfer size per request (est.; no measured times yet)", fontsize=10)
        ax.legend(fontsize=8)
    else:
        _note(ax, "no transfer data")
    _grid(ax)

    ax = bottom[2]
    if turn_of:
        pts = [(turn_of[r], preq[r]["tokens"]) for r in turn_of if r in preq]
        ax.scatter(*zip(*pts), s=5, color=PREFILL_C, alpha=0.4)
        by = defaultdict(list)
        for t, v in pts:
            by[t].append(v)
        ks = sorted(by)
        ax.plot(ks, [np.median(by[k]) for k in ks], color="#FFFFFF", lw=1.5, label="median")
        ax.set_xlabel("conversation turn", fontsize=9)
        ax.set_ylabel("input tokens", fontsize=9)
        ax.set_title(f"Context growth by turn ({len(set(conv_of.values()))} conversations)", fontsize=10)
        ax.legend(fontsize=8)
    elif R and R["latency_s"]:
        lat = [l for l, s, t in zip(R["latency_s"], R["status"], R["finish"]) if s < 400 and in_win(t)]
        ax.hist(lat, bins=40, color=DECODE_C, alpha=0.75)
        for q, c in ((50, "#FFFFFF"), (90, XFER_C)):
            ax.axvline(_pct(lat, q), color=c, ls="--", lw=1, label=f"p{q} {_pct(lat, q):.0f}s")
        ax.legend(fontsize=8)
        ax.set_xlabel("router E2E latency (s)", fontsize=9)
        ax.set_ylabel("requests", fontsize=9)
        ax.set_title("E2E latency (no client turn data: lm_eval run)", fontsize=10)
    else:
        _note(ax, "no client events.jsonl (turn index) and no router log")
    _grid(ax)

    fig.subplots_adjust(top=0.975, bottom=0.03, left=0.06, right=0.94)
    if out_png:
        fig.savefig(out_png, dpi=110, facecolor="#111111")
        print(f"Plot saved to: {out_png}")
        plt.close(fig)
    else:
        _save_or_show(fig, None)

    summary = make_summary(label, P, D, R, C, preq, match, same_id, (K, B, wait_ll), state_mib, tp,
                           t_start, t_end, turn_of, Ds, None, Ps, route_branch)
    print(summary)
    if out_png:
        md = Path(out_png).with_name(Path(out_png).stem + "_summary.md")
        md.write_text(summary + "\n")
        print(f"Summary saved to: {md}")
    return 0


def make_summary(label, P, D, R, C, preq, match, same_id, X, state_mib, tp,
                 t_start, t_end, turn_of, Ds, Xs, Ps=None, route_branch=None) -> str:
    K, B, wait_ll = X  # measured server metrics, suffix-only bytes estimate, Little's-law decode wait
    pe, de = _primary(P), _primary(D)
    single = len(Ds) == 1
    Ps = Ps or [P]
    single_p = len(Ps) == 1
    dn = [d["name"] for d in Ds]
    L = [f"# P/D summary — {label}", "",
         f"- window: {t_start:%H:%M:%S} – {t_end:%H:%M:%S} UTC "
         f"({(t_end - t_start).total_seconds() / 60:.1f} min)"]
    L += [f"- prefill log{'' if single_p else ' ' + p['name']}: `{p['path']}`" for p in Ps]
    L += [f"- decode log{'' if single else ' ' + d['name']}: `{d['path']}`" for d in Ds]
    if R:
        L.append(f"- router log: `{R['path']}`")
    if C:
        L.append(f"- client events: `{C['path']}`")
    dec_arr = f"decode arrivals: {len(D['arrivals'])}" if single else \
        f"decode arrivals: {len(D['arrivals'])} total (" + ", ".join(
            f"{d['name']} {len(d['arrivals'])} = {100 * len(d['arrivals']) / max(1, len(D['arrivals'])):.1f}%"
            for d in Ds) + ")"
    pre_arr = f"prefill arrivals: {len(P['arrivals'])}" if single_p else \
        f"prefill arrivals: {len(P['arrivals'])} total (" + ", ".join(
            f"{p['name']} {len(p['arrivals'])} = {100 * len(p['arrivals']) / max(1, len(P['arrivals'])):.1f}%"
            for p in Ps) + ")"
    L += ["", "## Requests", "",
          f"- {pre_arr}; {dec_arr}",
          f"- prefill↔decode pairing by input tokens (FIFO): {len(match)}/{len(D['arrivals'])} "
          f"paired; same numeric id on both nodes for {same_id} of them "
          "(ids are per-server counters, equal only when hand-off order is preserved)"]
    if R:
        okn = sum(1 for s in R["status"] if s < 400)
        L.append(f"- router chat completions: {okn} 2xx, {len(R['status']) - okn} 4xx/5xx "
                 "(4xx/5xx may include client retries outside the server window)")
        if R["routes"]:
            by_w = defaultdict(int)
            for r in R["routes"]:
                by_w[(r[1], r[4])] += 1
            pol = sorted({(r[1], r[2]) for r in R["routes"]})
            L.append(f"- router sampled `mesh::route` decisions: {len(R['routes'])}; policy "
                     + ", ".join(f"{p_}={q}" for p_, q in pol) + "; by worker: "
                     + ", ".join(f"{p_} {u.split('//')[-1]} {n}" for (p_, u), n in sorted(by_w.items())))
            if route_branch:
                L.append("- routing branch (hit = session already pinned, new = first request of a session, "
                         "rebind/expired = re-assigned): "
                         + ", ".join(f"{p_} {b}={n}" for (p_, b), n in sorted(route_branch.items())))
    if C and C["align"]:
        a = C["align"]
        L.append(f"- client samples: {len(a['samples'])}; matched to prefill requests: "
                 f"{len(a['pairs'])}; clock alignment hit {a['score']}/{a['n_probe']} probes; "
                 f"conversations: {len({s['conv'] for s in a['samples']})}")
    done = [r for r in preq.values() if r["done"] and r["first_sched"]]
    if done:
        q = [(r["first_sched"] - r["arrive"]).total_seconds() for r in done]
        pf = [(r["done"] - r["arrive"]).total_seconds() for r in done]
        L.append(f"- prefill queue (arrival→first schedule): p50 {_pct(q, 50):.1f}s p90 {_pct(q, 90):.1f}s; "
                 f"arrival→prefill done: p50 {_pct(pf, 50):.1f}s p90 {_pct(pf, 90):.1f}s")
    hand = []
    darr = {a[1]: a[0] for a in D["arrivals"]}
    for drid, prid in match.items():
        r = preq.get(prid)
        if r and r["done"]:
            hand.append((darr[drid] - r["done"]).total_seconds())
    if hand:
        L.append(f"- prefill done → decode arrival (router hand-off): p50 {_pct(hand, 50):.1f}s "
                 f"p90 {_pct(hand, 90):.1f}s")
    tot_in = sum(r["tokens"] for r in preq.values())
    tot_cached = sum(r["cached"] or 0 for r in preq.values())
    tot_new = sum(r["new"] for r in preq.values())
    if tot_in:
        L.append(f"- prefill tokens: input {tot_in:,}, computed {tot_new:,}, prefix-cached at first "
                 f"schedule {tot_cached:,} ({100 * tot_cached / tot_in:.1f}%)")

    L += ["", "## KV transfer", ""]
    L.append(f"- producer `transfer failed` (unique reqs): {len(P['prod_fail'])}; "
             f"RDMA chunk errors: {len(P['rdma_err'])} "
             f"(block {sum(1 for r in P['rdma_err'] if r[1] == 'block')}, "
             f"slot {sum(1 for r in P['rdma_err'] if r[1] == 'slot')}); "
             f"Mooncake sync timeouts (per rank): {len(P['sync_timeout'])}")
    for who, d in ([("decode", D)] if single else [(d["name"], d) for d in Ds] + [("all decodes", D)]):
        L.append(f"- {who}: producer-reported failures {len(d['cons_fail'])}, "
                 f"`KV receive failed` aborts {len(d['recv_fail'])}, "
                 f"reqs still waiting 30s after KV request: {len(d['stalls'])} "
                 f"({100 * len(d['stalls']) / max(1, len(d['arrivals'])):.0f}% of decode arrivals)")
    if K:
        L.append(f"- measured (aiperf server metrics `{K['path']}`, profiling window only, only the endpoints "
                 "aiperf scraped; Prometheus buckets 0.1/0.2/0.5/1/2 s..., so percentiles are coarse):")
        names = {KV_METRIC: "KV load (park → all PP stages done)",
                 QUEUE_METRIC: "queue (engine receipt → first forward; on a decode incl. the KV wait)",
                 TTFT_METRIC: "local TTFT (API arrival → first output)"}
        for metric in (KV_METRIC, QUEUE_METRIC, TTFT_METRIC):
            for s in K["hist"].get(metric, []):
                L.append(f"  - {s['node']} {names[metric]}: n={s['n']} mean {s['mean']:.3f}s (exact); "
                         f"p50 {s['p50']:.3f}s p90 {s['p90']:.3f}s p99 {s['p99']:.3f}s (linear inside buckets); "
                         f"buckets: {s['shares']}")
        for s in K["hist"].get(KV_METRIC, []):
            L.append(f"  - {s['node']} KV load per DP rank (rank n mean): "
                     + ", ".join(f"{r} {n} {m_:.3f}s" for r, n, m_ in s["ranks"]))
    else:
        L.append("- KV transfer time: not measured in this directory (no results/**/server_metrics_export.csv; "
                 "aiperf writes it when the client finishes)")
    if wait_ll is not None:
        L.append(f"- decode wait (admission + KV), Little's-law estimate from Engine Waiting counts: "
                 f"mean {wait_ll:.2f}s per request (sampled at the stats cadence; estimate)")
    if B["bytes"]:
        gb = B["cum"][-1] / 1e9
        span = (B["t"][-1] - B["t"][0]).total_seconds() or 1
        reqs, cached, total = B["counts"]
        if total:
            L.append(f"- decode cache counters: {reqs} reqs, mean prompt {total / reqs:,.0f} tokens, held on "
                     f"the decode {cached / reqs:,.0f}, received suffix {(total - cached) / reqs:,.0f} "
                     f"({100 * (total - cached) / total:.1f}%)")
        L.append(f"- est. bytes moved (suffix-only receive + whole state): {gb:.1f} GB over {span / 60:.1f} min "
                 f"= {gb / span:.3f} GB/s; mean {np.mean(B['bytes']) / 2**20:.0f} MiB/request "
                 f"(suffix KV {np.mean(B['kv']) / 2**20:.0f} MiB at {KV_BYTES_PER_TOKEN:,} B/token = "
                 f"{MLA_LAYERS}×{MLA_BYTES_PER_TOKEN_LAYER} MLA + {INDEX_LAYERS}×{INDEX_BYTES_PER_TOKEN_LAYER} "
                 f"indexer, + state slot {B['slot'] / 2**20:.0f} MiB); held share from {B['src']}")
    L.append("- per-request bytes and blocks are not logged at INFO (mooncake connector DEBUG only)")
    L += ["", "## Throughput and KV usage", ""]
    rows = [("prefill" if single_p else p["name"], _primary(p)) for p in Ps] + \
        [("decode" if single else d["name"], _primary(d)) for d in Ds]
    for who, e in rows:
        L.append(f"- {who}: prompt tok/s mean(active) {(_active_mean(e, 'prompt') or 0):.0f} "
                 f"max {max(e['prompt']):.0f}; gen tok/s mean(active) {(_active_mean(e, 'gen') or 0):.0f} "
                 f"max {max(e['gen']):.0f}; GPU KV peak {max(e['kv']):.1f}%; "
                 f"max running {max(e['running'])}, max waiting {max(e['waiting'])}")
    if not single_p:
        L.append(f"- sum over prefills: prompt tok/s mean(active) "
                 f"{sum((_active_mean(_primary(p), 'prompt') or 0) for p in Ps):.0f}; "
                 f"max running {sum(max(_primary(p)['running']) for p in Ps)}")
    if not single:
        L.append(f"- sum over decodes: gen tok/s mean(active) "
                 f"{sum((_active_mean(_primary(d), 'gen') or 0) for d in Ds):.0f}; "
                 f"max running {sum(max(_primary(d)['running']) for d in Ds)}")
    gen_tot = sum(_integral(_primary(d)["ts"], _primary(d)["gen"]) for d in Ds)
    L.append(f"- decode generated tokens (integrated Engine gen tok/s): {gen_tot / 1e6:.2f} M"
             + ("" if single else " (" + ", ".join(
                 f"{d['name']} {_integral(_primary(d)['ts'], _primary(d)['gen']) / 1e6:.2f} M" for d in Ds) + ")"))
    for d in Ds:
        who = "decode" if single else d["name"]
        bp = d["backpressure"]
        if bp:
            L.append(f"- {who} parked peak {max(b[1] for b in bp)}, resident peak "
                     f"{max(b[4] for b in bp)}/{bp[-1][5]}, kv_usage peak {max(b[6] for b in bp):.2f}")
        e = _primary(d)
        if e["hit"]:
            h = [x for x in e["hit"] if not np.isnan(x)]
            if h:
                L.append(f"- {who} prefix hit rate (Engine line): mean {np.mean(h):.1f}%, "
                         f"max {max(h):.1f}%, samples {len(h)}")
        if d["cache_pools"]:
            _, pg, st, sc, cb = d["cache_pools"][-1]
            L.append(f"- {who} [Cache Pools] (last, cumulative): paged-hit {pg:.2f}%, state-hit {st:.2f}%, "
                     f"state-hit+ckpt {sc:.2f}%, combined {cb:.2f}%")
        if d["cache_interval"]:
            ci = d["cache_interval"]
            L.append(f"- {who} [Cache Stats Interval] ({len(ci)} intervals): hit mean "
                     f"{np.mean([c[1] for c in ci]):.2f}%, lost-to-checkpoint mean "
                     f"{np.mean([c[3] for c in ci]):.2f}%")
    if P["cache_pools"]:
        _, pg, st, sc, cb = P["cache_pools"][-1]
        L.append(f"- prefill [Cache Pools] (last, cumulative): paged-hit {pg:.2f}%, state-hit {st:.2f}%, "
                 f"combined {cb:.2f}%")
    for p in Ps:
        cp = p["cache_pool"]
        ret = [r for r in cp["retained"] if not np.isnan(r)]
        if ret:
            pk = cp["retained"].index(max(ret))
            tail_ = [(t, r) for t, r in zip(cp["ts"][pk:], cp["retained"][pk:]) if not np.isnan(r)]
            tmin = min(tail_, key=lambda x: x[1])
            first0 = next((t.strftime("%H:%M:%S") for t, r in tail_ if r == 0), "never")
            L.append(f"- {p['name']} [Cache Pool]: retained-cache peak {int(max(ret))} blocks at {cp['ts'][pk]:%H:%M:%S}, "
                     f"min after peak {int(tmin[1])} at {tmin[0]:%H:%M:%S} (first zero after peak: {first0}); "
                     f"evicted total {int(cp['evicted_total'][-1])} blocks, peak {int(max(cp['evicted']))} per interval")
    for d in Ds:
        if d["mtp"]["al"]:
            L.append(f"- {'decode' if single else d['name']} MTP acceptance length mean {np.mean(d['mtp']['al']):.2f}")
    for who, p in [("LMCache CPU offload" if single_p else f"{p['name']} LMCache CPU offload", p) for p in Ps]:
        if p["lmc_store"]:
            gb = sum(x[2] for x in p["lmc_store"])
            cost = [x[3] for x in p["lmc_store"]]
            L.append(f"- {who}: {len(p['lmc_store'])} rank-saves, {gb:.1f} GB stored, "
                     f"per-save cost p50 {np.median(cost):.0f} ms, p90 {_pct(cost, 90):.0f} ms, max {max(cost):.0f} ms; "
                     f"abandoned-save lines {len(p['abandoned'])}")
    if turn_of:
        L.append(f"- client turns per conversation: max {max(turn_of.values())}")
    if P["load_pin"]:
        lp = P["load_pin"]
        L.append(f"- prefill load-pin (patch 0110): cap {lp[-1][5]:.2f} of {lp[-1][3]} blocks; pinned_blocks "
                 f"peak {max(r[1] for r in lp)} ({max(r[2] for r in lp):.1f}%), mean {np.mean([r[1] for r in lp]):.0f}; "
                 f"parked_loads peak {max(r[4] for r in lp)}; deferred total {lp[-1][7]} ({len(lp)} samples)")
    for who, d in [("prefill" if single_p else p["name"], p) for p in Ps] + \
            [("decode" if single else d["name"], d) for d in Ds]:
        if d["conv_evict"]:
            ce = d["conv_evict"]
            agg = defaultdict(int)
            for r in ce:
                for k_, v_ in r[1].items():
                    agg[k_] += v_
            L.append(f"- {who} [CONV-EVICT] (patch 0111) interval sums: "
                     + " ".join(f"{k_}={v_}" for k_, v_ in agg.items())
                     + "; cumulative last: " + " ".join(f"{k_}={v_}" for k_, v_ in ce[-1][2].items()))

    L += ["", "## Decode gen tok/s by Running bucket (40-wide, Engine samples inside the window)", ""]
    for d in Ds:
        e = _primary(d)
        b = defaultdict(list)
        for ts, g, r in zip(e["ts"], e["gen"], e["running"]):
            if t_start <= ts <= t_end:
                b[(r // 40) * 40].append(g)
        L.append(f"- {'decode' if single else d['name']}: " + "; ".join(
            f"{k_}-{k_ + 39}: {np.mean(v_):.0f} tok/s (n={len(v_)})" for k_, v_ in sorted(b.items())))
    return "\n".join(L)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _pick(run_dir: Path, patterns: List[str]) -> Optional[str]:
    for pat in patterns:
        hits = sorted(run_dir.glob(pat), key=lambda p: p.stat().st_size, reverse=True)
        if hits:
            return str(hits[0])
    return None


def discover_decodes(run_dir: Path) -> List[str]:
    """Largest decode-*.log in every decode*/ directory (decode, decode2, decodeB, ...)."""
    out = []
    for d in sorted(p for p in run_dir.glob("decode*") if p.is_dir()):
        log = _pick(d, ["decode*.log", "*.log"])
        if log:
            out.append(log)
    return out


def discover_prefills(run_dir: Path) -> List[str]:
    """Largest prefill-*.log in every prefill*/ directory (prefill, prefillB, prefill2, ...)."""
    out = []
    for d in sorted(p for p in run_dir.glob("prefill*") if p.is_dir()):
        log = _pick(d, ["prefill*.log", "*.log"])
        if log:
            out.append(log)
    return out


def discover(run_dir: Path) -> Dict[str, Optional[str]]:
    return {
        "prefill": discover_prefills(run_dir) or [_pick(run_dir, ["**/prefill*.log"])],
        "decode": discover_decodes(run_dir) or [_pick(run_dir, ["**/decode*.log"])],
        "router": _pick(run_dir, ["router*/router*.log", "router*/*.log", "**/router*.log"]),
        "client": _pick(run_dir, ["client*/**/events.jsonl", "**/events.jsonl"]),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Visualize an Atom prefill/decode (P/D) run: throughput on both nodes, "
                    "KV transfers (rate, latency estimate, failures, backlog, bytes), KV "
                    "utilization, LMCache offload, input length and cache hits.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example:\n  python3 utils/visualize_atom_logs_PD.py "
               "experiments/<date>/run1_conc48_gsm8k -o run1_conc48_gsm8k/pd_dashboard.png\n",
    )
    parser.add_argument("run_dir", type=str, help="Run folder with prefill*/, decode*/, router/, client/")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output PNG (default: <run_dir>/pd_dashboard.png). "
                             "A <stem>_summary.md is written next to it.")
    parser.add_argument("--prefill", type=str, action="append", default=None,
                        help="Prefill server log (repeat once per prefill server)")
    parser.add_argument("--decode", type=str, action="append", default=None,
                        help="Decode server log (repeat once per decode server)")
    parser.add_argument("--router", type=str, default=None, help="atomesh router log")
    parser.add_argument("--client-events", type=str, default=None,
                        help="Endpoints client events.jsonl (conversation id, turn, TTFT)")
    parser.add_argument("--no-router", action="store_true", help="Ignore the router log")
    parser.add_argument("--no-client", action="store_true", help="Ignore client events.jsonl")
    parser.add_argument("-l", "--label", type=str, default=None, help="Title label (default: run dir name)")
    parser.add_argument("--server-metrics", type=str, default=None,
                        help="aiperf server_metrics_export.csv (default: newest <run_dir>/results/**/)")
    parser.add_argument("--no-metrics-json", action="store_true",
                        help="Skip the timeslice JSON next to the CSV (large; run-wide numbers only)")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    found = discover(run_dir) if run_dir.is_dir() else {}
    prefills = [p for p in (args.prefill or found.get("prefill") or []) if p]
    decodes = [d for d in (args.decode or found.get("decode") or []) if d]
    router = None if args.no_router else (args.router or found.get("router"))
    client = None if args.no_client else (args.client_events or found.get("client"))
    for name, path in [("prefill", p) for p in prefills] + [("decode", d) for d in decodes]:
        if not path or not Path(path).exists():
            print(f"ERROR: {name} log not found (looked under {run_dir}; use --{name}).")
            return 1
    if not prefills:
        print(f"ERROR: no prefill*/prefill-*.log under {run_dir}; use --prefill.")
        return 1
    if not decodes:
        print(f"ERROR: no decode*/decode-*.log under {run_dir}; use --decode.")
        return 1
    out = args.output or str(run_dir / "pd_dashboard.png")
    label = args.label or run_dir.resolve().name
    return build(run_dir, prefills, decodes, router, client, out, label,
                 server_metrics=args.server_metrics, metrics_json=not args.no_metrics_json)


if __name__ == "__main__":
    raise SystemExit(main())
