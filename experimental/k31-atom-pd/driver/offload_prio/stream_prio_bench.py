#!/usr/bin/env python3
"""Offload side-stream priority microbenchmark (one GPU, one process per arm, no model).

Mimics the ATOM LMCache save path on a busy prefill rank:
  * "forward": a thread keeps ~TARGET_MS of bf16 GEMM work queued (host run-ahead) on FWD_STREAMS
    default-priority streams created first (with 4 of them every normal-priority HW queue of the default
    GPU_MAX_HW_QUEUES=4 pool carries forward work, the worst case of the hypothesis);
  * "save": every PERIOD_S, a gather pack (index_select of KV blocks into a staging buffer) on a pack
    stream, an event handoff, a D2H copy into pinned host memory on a copy stream, then a host fence --
    the same two-side-stream shape as atom_lmcache_staging.run_staged_pipeline. The side streams are
    created the way ATOM_OFFLOAD_STREAM_PRIORITY creates them: torch.cuda.Stream() for "default",
    torch.cuda.Stream(priority=priority_range()[1]) for "high".
Per save it reports wall latency and the GPU-event split (pack / copy / transfer span / queue = wall - span),
and the forward's GEMM throughput, so the cost of the arm to the forward is visible too.

HIP env (GPU_MAX_HW_QUEUES, DEBUG_HIP_IGNORE_STREAM_PRIORITY) must be set before the process starts: run one
arm per process (run_bench.sh does).
"""

import argparse
import collections
import json
import os
import statistics
import threading
import time

import torch


def pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="label for the output")
    ap.add_argument("--priority", choices=("default", "high"), default="default")
    ap.add_argument("--fwd-streams", type=int, default=4)
    ap.add_argument("--fwd-null-stream", action="store_true", help="forward on the null stream (1 stream)")
    ap.add_argument("--pre-streams", type=int, default=0, help="idle default-priority streams created before the side streams")
    ap.add_argument("--target-ms", type=float, default=1000.0, help="GPU work kept queued by the forward")
    ap.add_argument("--gemm", default="8192,8192,8192", help="M,N,K of the forward bf16 GEMM")
    ap.add_argument("--chunk-bytes", type=int, default=2_211_840, help="bytes per LMCache chunk (K3.1 stage: 3 MLA layers x 1024 tok)")
    ap.add_argument("--save-chunks", default="1,8,32", help="cycled save sizes in chunks")
    ap.add_argument("--kv-gib", type=float, default=2.0)
    ap.add_argument("--host-gib", type=float, default=1.0, help="pinned host pool (hipHostMalloc)")
    ap.add_argument("--period-s", type=float, default=0.2)
    ap.add_argument("--warmup-s", type=float, default=10.0)
    ap.add_argument("--duration-s", type=float, default=90.0)
    ap.add_argument("--out", required=True, help="JSON summary path (per-save rows go to <out>.saves.csv)")
    a = ap.parse_args()

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    least, greatest = torch.cuda.Stream.priority_range()

    # Forward streams first: they take the first normal-priority HW queues.
    if a.fwd_null_stream:
        fwd_streams = [torch.cuda.default_stream(dev)]
    else:
        fwd_streams = [torch.cuda.Stream() for _ in range(a.fwd_streams)]
    pre = [torch.cuda.Stream() for _ in range(a.pre_streams)]
    for s in pre:  # touch them so a lazily-assigned HW queue is really taken
        with torch.cuda.stream(s):
            torch.empty(1, device=dev).zero_()
    if a.priority == "high":
        pack_s, copy_s = torch.cuda.Stream(priority=greatest), torch.cuda.Stream(priority=greatest)
    else:
        pack_s, copy_s = torch.cuda.Stream(), torch.cuda.Stream()

    m, n, k = (int(x) for x in a.gemm.split(","))
    A = [torch.randn(m, k, device=dev, dtype=torch.bfloat16) for _ in fwd_streams]
    B = [torch.randn(k, n, device=dev, dtype=torch.bfloat16) for _ in fwd_streams]
    C = [torch.empty(m, n, device=dev, dtype=torch.bfloat16) for _ in fwd_streams]

    chunk = a.chunk_bytes
    nblocks = int(a.kv_gib * (1 << 30)) // chunk
    kv = torch.randint(0, 255, (nblocks, chunk), dtype=torch.uint8, device=dev)
    sizes = [int(x) for x in a.save_chunks.split(",")]
    staging = torch.empty((max(sizes), chunk), dtype=torch.uint8, device=dev)
    id_pool = torch.randint(0, nblocks, (4096,), dtype=torch.int64, device=dev)
    host_rows = int(a.host_gib * (1 << 30)) // chunk
    host = torch.empty((host_rows, chunk), dtype=torch.uint8).pin_memory()
    torch.cuda.synchronize()

    # Calibrate one GEMM alone.
    for _ in range(5):
        torch.matmul(A[0], B[0], out=C[0])
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(50):
        torch.matmul(A[0], B[0], out=C[0])
    torch.cuda.synchronize()
    gemm_ms = (time.perf_counter() - t) * 1000 / 50
    per_stream_ms = a.target_ms / len(fwd_streams)
    batch = 8
    max_batches = max(1, int(per_stream_ms / (gemm_ms * batch)))

    stop = threading.Event()
    measuring = threading.Event()
    done_gemms = [0]

    def forward():
        queues = [collections.deque() for _ in fwd_streams]
        while not stop.is_set():
            for i, s in enumerate(fwd_streams):
                with torch.cuda.stream(s):
                    for _ in range(batch):
                        torch.matmul(A[i], B[i], out=C[i])
                ev = torch.cuda.Event()
                ev.record(s)
                queues[i].append(ev)
                while len(queues[i]) > max_batches:
                    queues[i].popleft().synchronize()
                    if measuring.is_set():
                        done_gemms[0] += batch
        for q in queues:
            for ev in q:
                ev.synchronize()

    rows = []

    def save():
        ready = torch.cuda.Event()
        j = 0
        nxt = time.perf_counter()
        while not stop.is_set():
            nxt += a.period_s
            nchunks = sizes[j % len(sizes)]
            j += 1
            # Device-resident block IDs: no per-save upload on the null stream (whose HW queue may be busy).
            off = (j * max(sizes)) % (len(id_pool) - nchunks)
            ids = id_pool[off : off + nchunks]
            dst = (j * max(sizes)) % (host_rows - nchunks)
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            t0 = time.perf_counter()
            ev[0].record(pack_s)
            with torch.cuda.stream(pack_s):
                torch.index_select(kv, 0, ids, out=staging[:nchunks])
            ev[1].record(pack_s)
            ready.record(pack_s)
            copy_s.wait_event(ready)
            ev[2].record(copy_s)
            with torch.cuda.stream(copy_s):
                host[dst : dst + nchunks].copy_(staging[:nchunks], non_blocking=True)
            ev[3].record(copy_s)
            fence = torch.cuda.Event()
            fence.record(copy_s)
            t_f0 = time.perf_counter()
            fence.synchronize()
            t1 = time.perf_counter()
            wall = (t1 - t0) * 1000
            span = ev[0].elapsed_time(ev[3])
            if measuring.is_set():
                rows.append(dict(chunks=nchunks, wall_ms=wall, pack_ms=ev[0].elapsed_time(ev[1]),
                                 copy_ms=ev[2].elapsed_time(ev[3]), transfer_ms=span,
                                 sync_ms=(t1 - t_f0) * 1000, queue_ms=max(0.0, wall - span)))
            time.sleep(max(0.0, nxt - time.perf_counter()))

    tf = threading.Thread(target=forward, daemon=True)
    ts = threading.Thread(target=save, daemon=True)
    tf.start()
    ts.start()
    time.sleep(a.warmup_s)
    measuring.set()
    t_m0 = time.perf_counter()
    time.sleep(a.duration_s)
    measuring.clear()
    t_m = time.perf_counter() - t_m0
    stop.set()
    ts.join(timeout=30)
    tf.join(timeout=60)

    def summ(sel):
        out = {"n": len(sel)}
        for key in ("wall_ms", "queue_ms", "pack_ms", "copy_ms", "transfer_ms", "sync_ms"):
            xs = [r[key] for r in sel]
            out[key] = {"p50": pct(xs, 50), "p90": pct(xs, 90), "p99": pct(xs, 99),
                        "mean": statistics.fmean(xs) if xs else float("nan")}
        return out

    res = {
        "arm": a.arm, "priority": a.priority, "priority_range": [least, greatest],
        "pack_stream_priority": pack_s.priority, "copy_stream_priority": copy_s.priority,
        "fwd_streams": len(fwd_streams), "fwd_null_stream": a.fwd_null_stream, "pre_streams": a.pre_streams,
        "env": {k: os.environ.get(k) for k in ("GPU_MAX_HW_QUEUES", "DEBUG_HIP_IGNORE_STREAM_PRIORITY",
                                               "DEBUG_HIP_DYNAMIC_QUEUES", "HIP_VISIBLE_DEVICES")},
        "torch": torch.__version__, "hip": torch.version.hip,
        "gemm_ms_alone": gemm_ms, "queued_target_ms": a.target_ms,
        "fwd_gemms_per_s": done_gemms[0] / t_m, "fwd_gemms_per_s_alone": 1000 / gemm_ms,
        "all": summ(rows),
        "by_chunks": {str(c): summ([r for r in rows if r["chunks"] == c]) for c in sizes},
    }
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    with open(a.out + ".saves.csv", "w") as f:
        keys = list(rows[0]) if rows else []
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k_]:.3f}" if isinstance(r[k_], float) else str(r[k_]) for k_ in keys) + "\n")
    s = res["all"]
    print(f"{a.arm:28s} prio={pack_s.priority:>2} saves={s['n']:4d} wall p50/p90 {s['wall_ms']['p50']:8.1f}/"
          f"{s['wall_ms']['p90']:8.1f} ms  queue p50 {s['queue_ms']['p50']:8.1f}  pack p50 {s['pack_ms']['p50']:6.2f}"
          f"  copy p50 {s['copy_ms']['p50']:6.2f}  fwd {res['fwd_gemms_per_s']:7.1f}/s"
          f" (alone {res['fwd_gemms_per_s_alone']:.1f}/s)", flush=True)


if __name__ == "__main__":
    main()
