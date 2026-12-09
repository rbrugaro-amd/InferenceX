"""Opus (open HIP) MLA decode for ATOM + Kimi-K3 (gfx950, TP8 + DCP8 round-robin KV, fp8 q/KV, MTP q_len > 1).

Replaces aiter's production asm stage 1 (`mla_a8w8_qh32_qseqlen4_gqaratio32_lse_cprr_ps`) *and* the aiter split-KV reduce
for the target-model causal decode call only.  Everything else (draft model, q_len 1, non-causal, other shapes) falls
through to the original `mla_decode_fwd`.

Switch (env, read once):  ATOM_OPUS_MLA = 0 | off   (default, nothing changes)
                                          1 | on     (opus output replaces the asm output)

Hybrid dispatch (env, read once):  OPUS_MLA_MIN_BATCH = 11 (default) -- batches of 10 or fewer keep the asm kernel,
11 and above use opus.  The choice is made from the running / captured-graph batch, never the scheduled batch, so a
replayed graph always runs the kernel it was captured with.

Patch points in ATOM (see atom_opus_mla.patch):
  0. aiter_mla.py  prepare_decode (kv_indptr)   -> plan_early(...)    OPUS_MLA_PLAN_ASYNC only: start the plan
  1. aiter_mla.py  prepare_decode               -> update_plan(...)   host planner, once per step, OUTSIDE the CUDA graph
  2. aiter_mla.py  prepare_decode / capture / varlen capture -> attn_metadata.opus_plan = marker
  3. attention_mla.py  _forward_decode          -> select(...) picks the decode fn at the single mla_decode_fwd call site

CUDA-graph rules honoured: the plan lives in fixed-address persistent GPU buffers that are rewritten every step; the
stage-1 grid is fixed (NWG workgroups, work-list driven) and the reduce grid is fixed (MAXU units, unused units have 0 rows).

opus2 add-on (each env flag read once; all off => this module behaves exactly as without them):
  OPUS_MLA_DCP1=1        also take the DCP1 MTP target decode (C4: TP8, 12 or 16 heads per rank, q_len*H <= 128):
                         same kernel with cp_world_size 1 / g_kv_indptr = kv_indptr, planned with this step's
                         query-head count (ATOM_MLA_MIN_HEADS=12 -> 12 real heads, no zero pad; else 16).
                         Umbrella: it also turns on OPUS_MLA_FAST_PLAN below unless that is set explicitly
                         (=0 turns it off). Without OPUS_MLA_DCP1 it defaults off (DCP8 unchanged).
  OPUS_MLA_FAST_PLAN=1   the fused DCP1 planner / merge / metadata path (one flag for four former knobs):
                         - metadata skip: steps the opus plan covers skip aiter's get_mla_metadata_v1
                           (kn_get_mla_metadata_v1_2, ~78 us/step at C4); a decode call that then does not
                           fit the opus path raises;
                         - planner balance: only an XCD's last worker absorbs a remainder (no idle last column);
                         - planner auto: split count sized to the work (NWG, 3/4 or 1/2 active, cost-modelled);
                           OPUS_MLA_ACTIVE=n pins n active workers instead;
                         - deep merge: 16 bf16 partial pieces in flight, one row per wave (opus_reduce_deep).
  OPUS_MLA_PLAN_ASYNC=1  the step's plan leaves the host critical path: plan_early (patch point 0, as soon as
                         prepare_decode has kv_indptr) queues it on a native planner thread (the same opus_build_plan*
                         code, so the same plan bit for bit); update_plan then only enqueues opus_plan_fetch_kernel,
                         which waits on the GPU for the planner and copies the plan into the same persistent buffers
                         (no host build, no H2D copy on the caller's thread; graphs unchanged).
                         OPUS_MLA_PLAN_ASYNC_SPIN_US (default 50000): the planner thread spins this long after a job
                         before it sleeps; OPUS_MLA_PLAN_ASYNC_TIMEOUT_MS (default 10000): the fetch kernel traps if
                         the planner has not delivered by then
"""
import ctypes
import fcntl
import hashlib
import os
import subprocess
import sys
import time
import types

import numpy as np
import torch

MODE = os.environ.get("ATOM_OPUS_MLA", "0").strip().lower()
MODE = {"1": "on", "true": "on", "on": "on"}.get(MODE, "off")

MIN_BATCH = int(os.environ.get("OPUS_MLA_MIN_BATCH", "11"))  # smallest batch that goes to opus; below it, asm


def _flag(name: str, default: bool = False) -> bool:
    """An on/off env flag; unset or empty -> `default`, so an explicit 0 always turns it off."""
    raw = os.environ.get(name, "").strip().lower()
    return default if not raw else raw in ("1", "true", "on")


DCP1 = _flag("OPUS_MLA_DCP1")
# OPUS_MLA_DCP1=1 is the C4 umbrella: the fused DCP1 planner / merge / metadata path defaults on with it.
# OPUS_MLA_FAST_PLAN fuses the four former knobs (skip-meta, plan-balance, plan-auto, deep merge) into one flag.
FAST_PLAN = _flag("OPUS_MLA_FAST_PLAN", DCP1)
SKIP_META = FAST_PLAN
PLAN_BALANCE = FAST_PLAN
PLAN_AUTO = FAST_PLAN
ACTIVE = int(os.environ.get("OPUS_MLA_ACTIVE", "0"))  # > 0: workers given work (overrides PLAN_AUTO)
RED_DEEP = FAST_PLAN
_PLAN2 = PLAN_BALANCE or PLAN_AUTO or ACTIVE > 0
PLAN_ASYNC = _flag("OPUS_MLA_PLAN_ASYNC")
PLAN_ASYNC_SPIN_US = int(os.environ.get("OPUS_MLA_PLAN_ASYNC_SPIN_US", "50000"))
PLAN_ASYNC_TIMEOUT_MS = int(os.environ.get("OPUS_MLA_PLAN_ASYNC_TIMEOUT_MS", "10000"))
PLAN_ASYNC_SLOTS = 4  # host plan buffers of the planner thread

H_KERNEL = 96  # heads the kernel handles (TP8*DCP8 gathered heads of Kimi-K3)
SLOT = 128  # rows (token*H + head) per work chunk = 8 warps x 16
KVT = 32  # kv tile of the kernel
NWG = int(os.environ.get("OPUS_MLA_NWG", "256"))  # persistent workgroups (CUs of MI355X)
NXCD = 8
MAX_BS = int(os.environ.get("OPUS_MLA_MAX_BS", "64"))
MAX_NCH = 8  # max chunks per request supported by the unit table (q_len * 96 / 128, q_len <= 10)
MAXU = MAX_BS * MAX_NCH
ITEM_CAP = int(os.environ.get("OPUS_MLA_ITEM_CAP", "1024"))
WIP_INTS = NWG + 1
WIS_INTS = ITEM_CAP * 8
INFO_INTS = MAXU * 4
PLAN_INTS = WIP_INTS + WIS_INTS + INFO_INTS
SRC = os.environ.get("OPUS_MLA_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "opus_src"))
FLAGS = os.environ.get("OPUS_MLA_FLAGS", "-DFLATROWS -DPARTBF16").split()
LOG_EVERY = int(os.environ.get("OPUS_MLA_LOG_EVERY", "200"))
# Ragged-step planner in launch.cpp (read there; logged here): bucketed (default) or default.
PLANNER = os.environ.get("OPUS_MLA_PLANNER", "") or "bucketed"
PARTBF16 = "-DPARTBF16" in FLAGS

_P = ctypes.c_void_p
_lib = None
_state = None
_step = 0


def enabled() -> bool:
    return MODE != "off"


def uses_opus_for_batch(batch_size: int) -> bool:
    """Whether a runtime / captured-graph batch of this size uses opus rather than asm."""
    return batch_size >= MIN_BATCH


def _log(msg: str) -> None:
    print(f"[opus-mla] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------------------------------------
# kernel library
# --------------------------------------------------------------------------------------------------------------------
def _build_so() -> str:
    so = os.environ.get("OPUS_MLA_SO", "")
    if so and os.path.exists(so):
        return so
    hs = hashlib.sha1()
    for root, _, fs in os.walk(SRC):
        for f in sorted(fs):
            if f.endswith((".hpp", ".h", ".cpp")):
                hs.update(open(os.path.join(root, f), "rb").read())
    hs.update(" ".join(FLAGS).encode())
    build_dir = os.environ.get("OPUS_MLA_BUILD", "/tmp/opus_mla_build")
    os.makedirs(build_dir, exist_ok=True)
    so = os.path.join(build_dir, f"libopus_{hs.hexdigest()[:12]}.so")
    with open(so + ".lock", "w") as lk:  # 8 TP ranks race here: first builds, the rest wait
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.exists(so):
            t0 = time.time()
            cmd = ["hipcc", "-O3", "-std=c++20", "-Wno-unknown-warning-option", "-w", "-shared", "-fPIC", "-ffast-math",
                   "-D__HIP_PLATFORM_AMD__=1", "-fgpu-flush-denormals-to-zero", "-fno-offload-uniform-block",
                   "-mllvm", "--amdgpu-kernarg-preload-count=32", "-mllvm", "--lsr-drop-solution=1",
                   "-mllvm", "-enable-post-misched=0", "-mllvm", "-amdgpu-early-inline-all=true",
                   "-mllvm", "-amdgpu-function-calls=false", "--offload-arch=gfx950", f"-I{SRC}/inc",
                   "-I/app/aiter-test/csrc/include", *FLAGS, "-o", so + ".tmp", f"{SRC}/launch.cpp"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("opus-mla build failed:\n" + r.stderr[-3000:])
            os.replace(so + ".tmp", so)
            _log(f"built {so} in {time.time() - t0:.0f}s")
    return so


def _get_lib():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(_build_so())
        _I, _PI = ctypes.c_int, ctypes.POINTER(ctypes.c_int)
        _lib.opus_build_plan.restype = _I
        _lib.opus_build_plan.argtypes = [
            _P, _I, _I, _I, _I, _I, _I, _I, _I, _I, _P, _I, _PI, _PI,
        ]
        _lib.opus_build_plan_ragged.restype = _I
        _lib.opus_build_plan_ragged.argtypes = [
            _P, _P, _I, _I, _I, _I, _I, _I, _I, _I, _P, _I, _PI, _PI,
        ]
        _lib.opus_stage1.restype = ctypes.c_int
        _lib.opus_reduce.restype = ctypes.c_int
        if _PLAN2:
            _lib.opus_build_plan2.restype = ctypes.c_int
            _lib.opus_build_plan2.argtypes = [
                _P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, _P, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_float),
            ]
        if RED_DEEP:
            _lib.opus_reduce_deep.restype = ctypes.c_int
        if PLAN_ASYNC:
            for fn, args in (("opus_plan_async_init", [ctypes.c_int] * 6), ("opus_plan_async_submit", [_P, _P]),
                             ("opus_plan_async_publish", [_P, _P, _P, _P]), ("opus_plan_async_stats", [_P]),
                             ("opus_plan_async_wait", [ctypes.c_int, ctypes.c_int, _P])):
                getattr(_lib, fn).restype = ctypes.c_int
                getattr(_lib, fn).argtypes = args
    return _lib


# --------------------------------------------------------------------------------------------------------------------
# persistent state (fixed addresses -> safe to capture in CUDA graphs)
# --------------------------------------------------------------------------------------------------------------------
class _State:
    def __init__(self, device):
        assert not torch.cuda.is_current_stream_capturing(), "opus-mla state must be created outside graph capture"
        self.device = device
        i32 = dict(dtype=torch.int32, device=device)
        # One allocation and one H2D copy. The views keep stable addresses for
        # graph capture while exposing the three kernel ABI sections.
        self.plan = torch.zeros(PLAN_INTS, **i32)
        self.wip = self.plan[:WIP_INTS]
        self.wis = self.plan[WIP_INTS:WIP_INTS + WIS_INTS]
        self.info = self.plan[WIP_INTS + WIS_INTS:]
        self.oacc = torch.empty(ITEM_CAP * SLOT * 512, dtype=torch.bfloat16 if PARTBF16 else torch.float32, device=device)
        self.lacc = torch.empty(ITEM_CAP * SLOT, dtype=torch.float32, device=device)
        # Alternate pinned staging buffers. A buffer is not reused until its
        # previous async copy completes, avoiding the old every-step wait.
        self.host = [torch.zeros(PLAN_INTS, dtype=torch.int32).pin_memory() for _ in range(2)]
        self.ev = [torch.cuda.Event(), torch.cuda.Event()]
        self.host_busy = [False, False]
        self.last = {}
        self.pa_args = None  # OPUS_MLA_PLAN_ASYNC: planner arguments (bs, q_len, h written per step)


def _get_state(device=None):
    global _state
    if _state is None:
        _state = _State(device or torch.device("cuda", torch.cuda.current_device()))
        _log(f"mode={MODE} planner=native/{PLANNER} NWG={NWG} item_cap={ITEM_CAP} max_bs={MAX_BS} "
             f"partial={'bf16' if PARTBF16 else 'fp32'} "
             f"oacc={_state.oacc.numel() * _state.oacc.element_size() / 2**20:.0f}MiB")
    return _state


# --------------------------------------------------------------------------------------------------------------------
# host planner (== opus_v2/opus_ab.py plan_flat_x with XPLAN=2: XCD-aware, fills all 32 WGs of each XCD)
# --------------------------------------------------------------------------------------------------------------------
def plan(qo_h: np.ndarray, kvp_h: np.ndarray, H: int = H_KERNEL):
    """qo_h/kvp_h: int64 [bs+1] (query-token indptr, rank-local kv indptr).
    Returns wip [NWG+1], wis [items,8], info [units,4].  WG id w runs on XCD w % 8; WGs of one XCD form columns of NCH
    (one per 128-row chunk) streaming the same KV tile range so the chunks share L2."""
    bs = len(qo_h) - 1
    Ts = [-(-int(kvp_h[b + 1] - kvp_h[b]) // KVT) for b in range(bs)]
    nrows = [int(qo_h[b + 1] - qo_h[b]) * H for b in range(bs)]
    nch = [-(-nrows[b] // SLOT) for b in range(bs)]
    NCH = max(nch) if bs else 0
    assert NCH <= MAX_NCH, f"opus-mla: {NCH} chunks per request > {MAX_NCH}"
    load = [0] * NXCD
    own = [[] for _ in range(NXCD)]
    for b in sorted(range(bs), key=lambda b: -Ts[b]):
        x = min(range(NXCD), key=lambda x: load[x])
        own[x].append(b)
        load[x] += Ts[b]
    per_wg = [[] for _ in range(NWG)]
    WPX = NWG // NXCD
    for x in range(NXCD):
        segs, s = [], 0
        for b in sorted(own[x]):
            segs.append((b, s, s + Ts[b]))
            s += Ts[b]
        S = s
        if S == 0 or NCH == 0:
            continue

        def add(w, c, lo, hi):
            for (b, s0, s1) in segs:
                t0, t1 = max(lo, s0) - s0, min(hi, s1) - s0
                if t1 <= t0 or c >= nch[b]:
                    continue
                L = int(kvp_h[b + 1] - kvp_h[b])
                nv = min(SLOT, nrows[b] - c * SLOT)
                qs_ = int(qo_h[b]) * H + SLOT * c
                per_wg[w].append([b, 0, qs_, qs_ + nv, int(kvp_h[b]) + KVT * t0, int(kvp_h[b]) + min(KVT * t1, L), 0, 0, c, t0])

        ell = NCH * S / WPX
        NFULL = WPX // NCH
        edges = [int(round(m * ell)) for m in range(NFULL + 1)]
        for m in range(NFULL):
            for c in range(NCH):
                add(x + NXCD * (m * NCH + c), c, edges[m], edges[m + 1])
        tail_lo, nextra = edges[NFULL], WPX - NFULL * NCH
        tl = S - tail_lo
        tot = tl * NCH
        for e in range(nextra):
            u_lo, u_hi = e * tot // nextra, (e + 1) * tot // nextra
            for c in range(NCH):
                a, bnd = max(u_lo, c * tl), min(u_hi, (c + 1) * tl)
                if bnd > a:
                    add(x + NXCD * (NFULL * NCH + e), c, tail_lo + (a - c * tl), tail_lo + (bnd - c * tl))
    flat = [it for wg in per_wg for it in wg]
    order = sorted(range(len(flat)), key=lambda i: (flat[i][0], flat[i][8], flat[i][9]))
    for rank, i in enumerate(order):
        flat[i][1] = rank
    wip = [0]
    for wg in per_wg:
        wip.append(wip[-1] + len(wg))
    units = {}
    for it in flat:
        k = (it[0], it[8])
        lo_, hi_ = units.get(k, (1 << 30, -1))
        units[k] = (min(lo_, it[1]), max(hi_, it[1] + 1))
    info = [[lo_, hi_, int(qo_h[b]) * H + SLOT * c, min(SLOT, nrows[b] - c * SLOT)] for (b, c), (lo_, hi_) in sorted(units.items())]
    wis = [it[:8] for it in flat]
    return (np.asarray(wip, dtype=np.int32), np.asarray(wis, dtype=np.int32).reshape(-1, 8),
            np.asarray(info, dtype=np.int32).reshape(-1, 4))


def _check_indptr(name: str, ptr: np.ndarray, bs: int) -> None:
    # The native planner sizes host vectors from these; garbage there would
    # otherwise surface inside the C++ planner rather than as a Python error.
    if ptr.shape[0] != bs + 1 or ptr[0] != 0 or (bs and int(np.diff(ptr).min()) < 0):
        raise RuntimeError(f"opus-mla: {name} is not a valid indptr for bs={bs}: {ptr.tolist()}")


def update_plan(kv_indptr_np: np.ndarray, bs: int, q_len: int, qo_indptr_np: np.ndarray = None,
                h: int = H_KERNEL) -> None:
    """Build and publish the native work plan once per DCP+MTP target-decode step.

    `qo_indptr_np` carries per-request query counts for adaptive verification (DSpark varlen
    verify); omit it and the batch is treated as uniformly `q_len` wide, which takes the same
    byte-for-byte plan as before this argument existed. `h`: query heads the plan is built for
    (H_KERNEL at DCP8; this rank's 12 or 16 on the OPUS_MLA_DCP1 path)."""
    global _step
    st = _get_state()
    lib = _get_lib()
    t0 = time.perf_counter()
    if bs > MAX_BS:
        raise RuntimeError(f"opus-mla: bs {bs} > OPUS_MLA_MAX_BS {MAX_BS} (raise OPUS_MLA_MAX_BS)")

    kvp_h = np.ascontiguousarray(kv_indptr_np[: bs + 1], dtype=np.int32)
    qop_h = None
    if qo_indptr_np is not None:
        qop_h = np.ascontiguousarray(qo_indptr_np[: bs + 1], dtype=np.int32)
        if np.array_equal(qop_h, np.arange(bs + 1, dtype=np.int32) * q_len):
            qop_h = None  # uniform: keep the scalar entry point and its identical plan
        else:
            _check_indptr("kv_indptr", kvp_h, bs)
            _check_indptr("qo_indptr", qop_h, bs)
            if int(np.diff(qop_h).max(initial=0)) * h > MAX_NCH * SLOT:
                raise RuntimeError(f"opus-mla: a request's query rows exceed {MAX_NCH} chunks: {qop_h.tolist()}")
    if PLAN_ASYNC and qop_h is None and not torch.cuda.is_current_stream_capturing():
        # OPUS_MLA_PLAN_ASYNC covers uniform steps; a ragged (varlen verify) step plans synchronously.
        _update_plan_async(st, lib, kvp_h, bs, q_len, h, t0)
        return
    host_slot = _step & 1
    if st.host_busy[host_slot]:
        st.ev[host_slot].synchronize()
    host = st.host[host_slot]
    n_items = ctypes.c_int()
    n_units = ctypes.c_int()
    tail = (ctypes.c_int(NWG), ctypes.c_int(NXCD), ctypes.c_int(ITEM_CAP), ctypes.c_int(MAXU),
            _P(host.data_ptr()), ctypes.c_int(PLAN_INTS), ctypes.byref(n_items), ctypes.byref(n_units))
    plan2 = _PLAN2 and qop_h is None  # the FAST_PLAN knobs apply to uniform steps only
    if plan2:
        n_active, model_us = ctypes.c_int(), ctypes.c_float()
        rc = lib.opus_build_plan2(
            _P(kvp_h.ctypes.data), bs, q_len, h, SLOT, KVT, NWG, ACTIVE if ACTIVE > 0 else (0 if PLAN_AUTO else NWG),
            1 if PLAN_BALANCE else 0, 16 if RED_DEEP else 4, NXCD, ITEM_CAP, MAXU, _P(host.data_ptr()), PLAN_INTS,
            ctypes.byref(n_items), ctypes.byref(n_units), ctypes.byref(n_active), ctypes.byref(model_us))
    elif qop_h is None:
        rc = lib.opus_build_plan(
            _P(kvp_h.ctypes.data), ctypes.c_int(bs), ctypes.c_int(q_len), ctypes.c_int(h),
            ctypes.c_int(SLOT), ctypes.c_int(KVT), *tail)
    else:
        rc = lib.opus_build_plan_ragged(
            _P(kvp_h.ctypes.data), _P(qop_h.ctypes.data), ctypes.c_int(bs), ctypes.c_int(h),
            ctypes.c_int(SLOT), ctypes.c_int(KVT), *tail)
    if rc != 0:
        raise RuntimeError(f"opus-mla native planner rc={rc} bs={bs} q_len={q_len}")

    st.plan.copy_(host, non_blocking=True)
    st.ev[host_slot].record()
    st.host_busy[host_slot] = True
    st.last = dict(items=n_items.value, units=n_units.value,
                   plan_ms=(time.perf_counter() - t0) * 1e3, bs=bs)
    if plan2:
        st.last.update(active=n_active.value, model_us=round(model_us.value, 1))
    _step += 1
    if LOG_EVERY and _step % LOG_EVERY == 0:
        _log(f"step {_step} bs={bs} items={st.last['items']} units={st.last['units']} plan={st.last['plan_ms']:.2f}ms")


# ---- OPUS_MLA_PLAN_ASYNC: planner thread + GPU-side fetch ------------------------------------------------------------
def _pa_args(st, lib, bs: int, q_len: int, h: int) -> np.ndarray:
    """The planner's arguments, exactly those the synchronous update_plan passes; starts the planner thread."""
    if st.pa_args is None:
        rc = lib.opus_plan_async_init(PLAN_INTS, PLAN_ASYNC_SLOTS, MAX_BS, PLAN_ASYNC_SPIN_US, 1, PLAN_ASYNC_TIMEOUT_MS)
        if rc != 0:
            raise RuntimeError(f"opus-mla: opus_plan_async_init rc={rc}")
        st.pa_args = np.array([0, 0, 0, SLOT, KVT, NWG, ACTIVE if ACTIVE > 0 else (0 if PLAN_AUTO else NWG),
                               1 if PLAN_BALANCE else 0, 16 if RED_DEEP else 4, NXCD, ITEM_CAP, MAXU, int(_PLAN2)],
                              dtype=np.int32)
        st.pa_out = np.zeros(12, dtype=np.int32)
        _log(f"plan async: planner thread on, {PLAN_ASYNC_SLOTS} slots, spin {PLAN_ASYNC_SPIN_US} us, "
             f"fetch timeout {PLAN_ASYNC_TIMEOUT_MS} ms")
    a = st.pa_args
    a[0], a[1], a[2] = bs, q_len, h
    return a


def _pa_refresh_last(st, lib, seq: int = 0) -> None:
    """st.last from the planner thread: job `seq` (waits for it), else the latest finished job."""
    o = st.pa_out
    if seq > 0:
        if lib.opus_plan_async_wait(seq, 60000, _P(o.ctypes.data)) != 0:
            raise RuntimeError(f"opus-mla: async plan {seq} not built")
    else:
        lib.opus_plan_async_stats(_P(o.ctypes.data))
    st.last.update(items=int(o[2]), units=int(o[3]), build_us=round(float(o[6:7].view(np.float32)[0]), 1))
    if _PLAN2:
        st.last.update(active=int(o[4]), model_us=round(float(o[5:6].view(np.float32)[0]), 1))
    if seq <= 0:
        st.last.update(failed=int(o[7]), published=int(o[8]), reused=int(o[9]), ready=int(o[10]))


def _update_plan_async(st, lib, kvp_h: np.ndarray, bs: int, q_len: int, h: int, t0: float) -> None:
    global _step
    args = _pa_args(st, lib, bs, q_len, h)
    seq = lib.opus_plan_async_publish(_P(kvp_h.ctypes.data), _P(args.ctypes.data), _P(st.plan.data_ptr()),
                                      _P(torch.cuda.current_stream().cuda_stream))
    if seq <= 0:
        raise RuntimeError(f"opus-mla: opus_plan_async_publish rc={seq} bs={bs} q_len={q_len}")
    st.last["seq"] = seq
    st.last["plan_ms"] = (time.perf_counter() - t0) * 1e3
    st.last["bs"] = bs
    _step += 1
    if LOG_EVERY and _step % LOG_EVERY == 0:
        _pa_refresh_last(st, lib)
        _log(f"step {_step} bs={bs} items={st.last['items']} units={st.last['units']} plan={st.last['plan_ms']:.2f}ms "
             f"(async: build={st.last['build_us']}us ready_at_publish={st.last['ready']}/{st.last['published']} "
             f"early={st.last['reused']}/{st.last['published']} failed={st.last['failed']})")


def plan_early(builder, kv_indptr_np: np.ndarray, scheduled_bs: int, running_bs: int, max_q_len: int) -> None:
    """OPUS_MLA_PLAN_ASYNC: queue this step's plan as soon as prepare_decode has written kv_indptr, so the planner
    thread works while the rest of the step is prepared. Same decision as the update_plan call site; update_plan
    reuses this job only if its inputs are still identical (else it queues a new one), so a wrong guess costs time,
    never correctness. A no-op without the flag."""
    if not PLAN_ASYNC or not enabled() or max_q_len <= 1 or getattr(builder, "is_sparse", False):
        return
    if scheduled_bs > MAX_BS or torch.cuda.is_current_stream_capturing():
        return
    if builder.dcp_world_size > 1:
        if not uses_opus_for_batch(running_bs):
            return
        h = H_KERNEL
    elif dcp1_step(builder, running_bs, max_q_len):
        h = builder.persistent_num_heads
    else:
        return
    st = _get_state()
    lib = _get_lib()
    kvp_h = np.asarray(kv_indptr_np[: scheduled_bs + 1], dtype=np.int32)
    if not kvp_h.flags.c_contiguous:
        kvp_h = np.ascontiguousarray(kvp_h)
    seq = lib.opus_plan_async_submit(_P(kvp_h.ctypes.data), _P(_pa_args(st, lib, scheduled_bs, max_q_len, h).ctypes.data))
    if seq <= 0:
        raise RuntimeError(f"opus-mla: opus_plan_async_submit rc={seq} bs={scheduled_bs} q_len={max_q_len}")


class PlanMarker:
    """attn_metadata.opus_plan: tells _forward_decode that this step's / graph's plan buffers are the target-decode plan.
    h: query heads the plan was built for (H_KERNEL at DCP8; 12 or 16 on the OPUS_MLA_DCP1 path). meta_built: aiter's
    metadata was built for this step too (False only with OPUS_MLA_FAST_PLAN on a planned step)."""
    __slots__ = ("bs", "q_len", "h", "meta_built")

    def __init__(self, bs: int, q_len: int, h: int = H_KERNEL, meta_built: bool = True):
        self.bs, self.q_len, self.h, self.meta_built = bs, q_len, h, meta_built


def make_marker(bs: int, q_len: int, h: int = H_KERNEL, meta_built: bool = True):
    """Also used by build_for_cudagraph_capture (allocates the persistent state outside the capture)."""
    _get_state()
    _get_lib()
    return PlanMarker(bs, q_len, h, meta_built)


# ---- opus2 add-on: DCP1 eligibility, metadata skip, capture plan ----------------------------------------------------
_skip_active = False  # the last decode step / capture skipped aiter's metadata (OPUS_MLA_FAST_PLAN)


def dcp1_step(builder, bs: int, max_q_len: int) -> bool:
    """OPUS_MLA_DCP1: whether a DCP1 step / captured graph of `bs` requests runs the opus decode (same test at
    capture and replay). DCP > 1 keeps the original cp_round_robin test in the caller."""
    if not (DCP1 and enabled()):
        return False
    h = getattr(builder, "persistent_num_heads", 0)
    eligible = (
        builder.dcp_world_size == 1
        and not builder.is_sparse
        and not getattr(builder, "kv_shuffled", False)
        and getattr(builder, "block_size", 0) == 1
        and h in (12, 16, 96)  # h96 patch: DP16 TP1 (96 heads/rank, cp 1)
        and 1 < max_q_len and max_q_len * h <= SLOT * MAX_NCH
        and uses_opus_for_batch(bs)
        and bs <= MAX_BS
        and not getattr(getattr(builder.model_runner, "config", None), "enable_tbo_decode", False)
    )
    return eligible and _dcp1_validated(h, max_q_len)


# ---- OPUS_MLA_DCP1 self-test (fail-closed) ----------------------------------------------------------------------
# The DCP1 shapes (12/16 heads: several MTP tokens per 32-row wave, partly filled waves, a causal tail of up to
# q_len - 1 tokens) are not exercised by the DCP8 path. Before the first DCP1 step / capture, each rank runs the
# exact decode path (plan + stage 1 + merge, with this process's OPUS_MLA_* knobs) on random fp8 data at C4 shapes and
# compares with an fp32 torch reference; on any mismatch the DCP1 path stays off for this process (aiter serves every
# call) and the per-case errors are logged. OPUS_MLA_DCP1_SELFTEST=0 skips it.
SELFTEST = os.environ.get("OPUS_MLA_DCP1_SELFTEST", "1") != "0"
SELFTEST_TOL = float(os.environ.get("OPUS_MLA_DCP1_SELFTEST_TOL", "0.03"))
_dcp1_checked = {}


def _dcp1_validated(h: int, q_len: int) -> bool:
    key = (h, q_len)
    if key not in _dcp1_checked:
        if not SELFTEST:
            _dcp1_checked[key] = True
        elif torch.cuda.is_current_stream_capturing():
            return False  # never decide (or launch) inside a capture; the capture builder runs first
        else:
            _dcp1_checked[key] = dcp1_selftest(h, q_len)
    return _dcp1_checked[key]


def _ref_decode(q, kv, idx, kvp, q_len, scale):
    """fp32 causal reference: K = the 576-wide row, V = its first 512; token t of a request with L KV tokens sees
    0 .. L - q_len + t."""
    outs = []
    for b in range(len(kvp) - 1):
        L = int(kvp[b + 1] - kvp[b])
        # gather as bytes (fp8 advanced indexing is not supported everywhere), then widen
        kb = kv.view(torch.uint8)[idx[int(kvp[b]): int(kvp[b + 1])].long()].view(kv.dtype).float()
        qb = q[b * q_len:(b + 1) * q_len].float()
        s = torch.einsum("thd,kd->thk", qb, kb) * scale
        pos = torch.arange(L, device=q.device)
        lim = L - q_len + torch.arange(q_len, device=q.device)
        s = s.masked_fill(pos[None, None, :] > lim[:, None, None], float("-inf"))
        outs.append(torch.einsum("thk,kd->thd", torch.softmax(s, dim=-1), kb[:, :512]))
    return torch.cat(outs, 0)


def dcp1_selftest(h: int, q_len: int, cases=None, verbose=True) -> bool:
    """Runs the DCP1 decode (this module's knobs) against _ref_decode; True if every case is within tolerance."""
    try:
        from aiter import dtypes

        fp8 = dtypes.fp8
    except Exception:  # noqa: BLE001
        fp8 = torch.float8_e4m3fn
    dev = torch.device("cuda", torch.cuda.current_device())
    st = _get_state(dev)
    _get_lib()
    gen = torch.Generator(device=dev).manual_seed(20261028)
    cases = cases or [(1, 700), (2, 4133), (4, 9001), (3, 33333), (4, 65536 + 777)]
    scale = 1.0 / (192 ** 0.5)
    ok, report = True, []
    for bs, ctx in cases:
        lens = np.array([max(q_len, ctx - 997 * b) for b in range(bs)], np.int64)
        kvp_np = np.zeros(bs + 1, np.int32)
        kvp_np[1:] = np.cumsum(lens)
        total = int(kvp_np[-1])
        kv = (torch.randn(total, 576, device=dev, generator=gen) * 0.5).to(fp8)
        idx = torch.randperm(total, device=dev, generator=gen).to(torch.int32)
        q = (torch.randn(bs * q_len, h, 576, device=dev, generator=gen) * 0.5).to(fp8)
        qo = torch.arange(bs + 1, device=dev, dtype=torch.int32) * q_len
        kvp = torch.from_numpy(kvp_np).to(dev)
        one = torch.ones((), dtype=torch.float32, device=dev)
        o = torch.full((bs * q_len, h, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        update_plan(kvp_np, bs, q_len, h=h)
        # through the call-site dispatch, with the marker a planned step carries (meta_built False under
        # OPUS_MLA_FAST_PLAN), so the self-test covers select() as the server runs it
        meta = types.SimpleNamespace(opus_plan=PlanMarker(bs, q_len, h, not SKIP_META))
        kv4 = kv.view(-1, 1, 1, 576)
        fn = select(meta, None, q=q, kv_buffer=kv4, o=o, q_scale=one, kv_scale=one, causal=True, cp_world_size=1,
                    max_q_len=q_len, page_size=1)
        if fn is not _decode:
            report.append(f"bs={bs} ctx={ctx} H={h} q={q_len}: select() did not take the opus path")
            ok = False
            continue
        fn(q, kv4, o, qo, kvp, idx, None, q_len, sm_scale=scale, q_scale=one, kv_scale=one, g_kv_indptr=None,
           cp_world_size=1, cp_rank=0)
        torch.cuda.synchronize()
        if PLAN_ASYNC:
            _pa_refresh_last(st, _get_lib(), st.last["seq"])
        ref = _ref_decode(q, kv, idx, kvp_np, q_len, scale)
        got = o.float()
        nan = int(torch.isnan(got).sum().item())
        err = (got - ref).abs().nan_to_num(float("inf")).max().item()
        cos = torch.nn.functional.cosine_similarity(got.nan_to_num(0).flatten(), ref.flatten(), dim=0).item()
        # worst rows: which (token, head) positions disagree
        row_err = (got - ref).abs().nan_to_num(float("inf")).amax(-1).view(bs, q_len, h)
        bad = (row_err > SELFTEST_TOL).nonzero().tolist()[:8]
        case_ok = nan == 0 and err <= SELFTEST_TOL and cos >= 0.9995
        ok &= case_ok
        report.append(f"bs={bs} ctx={ctx} H={h} q={q_len}: max|err|={err:.3e} cos={cos:.6f} nan={nan} "
                      f"items={st.last.get('items')} active={st.last.get('active', NWG)} "
                      f"{'ok' if case_ok else 'FAIL bad(b,t,h)=' + str(bad)}")
        del kv, idx, q, o, ref, got
    publish_empty_plan()
    torch.cuda.synchronize()
    if verbose:
        knobs = dict(balance=PLAN_BALANCE, auto=PLAN_AUTO, active=ACTIVE, red_deep=RED_DEEP, skip_meta=SKIP_META)
        if PLAN_ASYNC:
            knobs["plan_async"] = True
        _log(f"DCP1 self-test H={h} q_len={q_len} knobs={knobs}: {'PASS' if ok else 'FAIL -> DCP1 path OFF (aiter)'}")
        for line in report:
            _log("  " + line)
    return ok


def skip_meta_kwargs(planned: bool) -> dict:
    """kwargs for set_mla_persistent_worker_buffers: skip aiter's metadata on a planned step (OPUS_MLA_FAST_PLAN)."""
    global _skip_active
    if not SKIP_META:
        return {}
    _skip_active = planned
    return {"skip_build": True} if planned else {}


def publish_empty_plan() -> None:
    """A plan with no work, for the capture warm-up of a DCP1 graph: no step plan exists yet, and a stale one may
    describe a larger batch than the capture's tensors. Stage 1 and the merge then only launch and exit."""
    global _step
    st = _get_state()
    slot = _step & 1
    if st.host_busy[slot]:
        st.ev[slot].synchronize()
    st.host[slot].zero_()
    st.plan.copy_(st.host[slot], non_blocking=True)
    st.ev[slot].record()
    st.host_busy[slot] = True
    _step += 1


# --------------------------------------------------------------------------------------------------------------------
# call-site dispatch
# --------------------------------------------------------------------------------------------------------------------
def _opus_ok(marker, q, kv_buffer, o, q_scale, kv_scale, causal, cp_world_size, max_q_len, page_size) -> bool:
    if DCP1 and marker is not None and cp_world_size == 1:  # h96 patch: was `and marker.h != H_KERNEL`
        return (
            causal and max_q_len > 1 and page_size == 1
            and q.dim() == 3 and q.shape[1] == marker.h and q.shape[2] == 576 and q.is_contiguous()
            and "float8" in str(q.dtype) and "float8" in str(kv_buffer.dtype) and kv_buffer.is_contiguous()
            and o.is_contiguous() and o.dtype == torch.bfloat16 and o.shape[1] == marker.h and o.shape[2] == 512
            and q_scale is not None and kv_scale is not None and marker.q_len == max_q_len
        )
    return (
        marker is not None and causal and cp_world_size > 1 and max_q_len > 1 and page_size == 1
        and q.dim() == 3 and q.shape[1] == H_KERNEL and q.shape[2] == 576 and q.is_contiguous()
        and "float8" in str(q.dtype) and "float8" in str(kv_buffer.dtype) and kv_buffer.is_contiguous()
        and o.is_contiguous() and o.dtype == torch.bfloat16 and o.shape[2] == 512
        and q_scale is not None and kv_scale is not None and marker.q_len == max_q_len
    )


def select(attn_metadata, orig_fn, *, q, kv_buffer, o, q_scale, kv_scale, causal, cp_world_size, max_q_len, page_size):
    """Returns the function to call at the mla_decode_fwd call site: orig_fn (asm) or the opus decode."""
    if MODE == "off":
        return orig_fn
    marker = getattr(attn_metadata, "opus_plan", None)
    if not _opus_ok(marker, q, kv_buffer, o, q_scale, kv_scale, causal, cp_world_size, max_q_len, page_size):
        if SKIP_META and causal and max_q_len > 1 and (
            (marker is not None and not marker.meta_built) or (marker is None and _skip_active)
        ):
            raise RuntimeError(
                "OPUS_MLA_FAST_PLAN: aiter's MLA metadata was skipped for this step, but this decode call does not "
                f"fit the opus path (marker={'none' if marker is None else (marker.bs, marker.q_len, marker.h)}, "
                f"q {tuple(q.shape)} {q.dtype} contiguous={q.is_contiguous()}, cp={cp_world_size}, "
                f"max_q_len={max_q_len}, page={page_size}); unset OPUS_MLA_FAST_PLAN")
        return orig_fn
    return _decode


def _opus_decode(q, kv_buffer, o, qo_indptr, kv_indptr, kv_indices, sm_scale, q_scale, kv_scale, g_kv_indptr,
                 cp_world_size, cp_rank, out_o, out_lse):
    st = _get_state()
    lib = _get_lib()
    stream = _P(torch.cuda.current_stream().cuda_stream)
    kv2 = kv_buffer.view(-1, kv_buffer.shape[-1])
    rc = lib.opus_stage1(
        _P(q.data_ptr()), _P(kv2.data_ptr()), _P(qo_indptr.data_ptr()), _P(kv_indptr.data_ptr()),
        _P(kv_indices.data_ptr()), _P(st.wip.data_ptr()), _P(st.wis.data_ptr()), _P(st.oacc.data_ptr()),
        _P(st.lacc.data_ptr()), _P(0), _P(0), _P(g_kv_indptr.data_ptr()), ctypes.c_int(cp_world_size),
        ctypes.c_int(cp_rank), _P(q_scale.data_ptr()), _P(kv_scale.data_ptr()), ctypes.c_int(q.shape[1]),
        ctypes.c_int(kv2.shape[0]), ctypes.c_float(sm_scale), ctypes.c_int(NWG), ctypes.c_int(1), _P(0), stream)
    assert rc == 0, f"opus_stage1 rc={rc}"
    reduce = lib.opus_reduce_deep if RED_DEEP else lib.opus_reduce
    rc = reduce(_P(st.oacc.data_ptr()), _P(st.lacc.data_ptr()), _P(st.info.data_ptr()), _P(out_o.data_ptr()),
                _P(out_lse.data_ptr()), ctypes.c_int(MAXU), stream)
    assert rc == 0, f"opus_reduce rc={rc}"


def _decode(q, kv_buffer, o, qo_indptr, kv_indptr, kv_indices, kv_last_page_lens, max_seqlen_q, **kw):
    """Drop-in for mla_decode_fwd at the target-decode call site: writes the bf16 output into `o`, returns (o, lse)."""
    final_lse = torch.empty((q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device)
    g_kv_indptr = kw["g_kv_indptr"] if kw["g_kv_indptr"] is not None else kv_indptr  # DCP1: global == local
    _opus_decode(q, kv_buffer, o, qo_indptr, kv_indptr, kv_indices, kw["sm_scale"], kw["q_scale"], kw["kv_scale"],
                 g_kv_indptr, kw["cp_world_size"], kw["cp_rank"], o, final_lse)
    return o, final_lse
