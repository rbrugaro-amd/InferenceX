#!/bin/bash
# validate.sh: prefill r6-4372 (src/atom-k31-tp8-prefill-r6-4372, branch infx/k31-tp8dcp8-prefill-r6-4372 = prefill-r5
# e02a7da1f + the ROCm/ATOM #4372 port: ATOM_SCHED_ANCHOR_TIER_CHUNK (also through multi), ATOM_SCHED_RETAIN_WAITING_PREFIX,
# ATOM_SCHED_DROP_SUPERSEDED_CKPT, all default off) on ONE 8-GPU node, after unit_tests.sh passed (CPU, login node).
# Solo TP8/DCP8 prefill as notes/TP8_DCP8_ROWTAIL_GATHERS_2026-12-10.md section 6 ran it (notes/tp8dcp8/validate/
# solo_prefill.sh: render the P/D plan, keep prefill0's argv/env, real-AL GSM8K, then prefill_profile_bench.py phases).
# driver/solo_launch.sh is not used: it has no PREFILL_ATOM_SRC / GEMM-table / aiter-overlay hooks and forces GSM8K_N=0.
# From the login node, detached, only when the runner is idle (never sbatch/scancel; the runner queue does the work):
#   RUNNER=<s0|s1|...> IP=<node ip> setsid nohup bash notes/tp8dcp8/prefill_r6/validate.sh [arm ...] \
#     > runs/prefill_r6_validate.log 2>&1 &
# Every arm: D1b's prefill env (OVERRIDE, default overrides/nightly-tp8dcp8-1p2d-c64-d1bdiag.yaml), overlay
# src/aiter-qr-rs-ag, TP8 prefill GEMM tables, and the P/D argv (--enforce-eager, max-num-seqs 48, PD_ARGV=1) with the
# KV connector = lmcache_offload alone (the P/D prefill's CPU tier without the Mooncake producer, which needs decodes).
# The multi-connector chunk lookup is covered by the CPU tests (tests/test_anchor_tier_chunk.py); a single node cannot
# host the producer. Under block 128 x DCP 8 the hash block is 1,024 tokens = LMCache's chunk, so ANCHOR_TIER_CHUNK only
# logs that anchors are on the grid already (expected; see notes/NEXT_RUN_PREFILL_2026-12-12.md item 3).
# Arms (default: on off on16k), ~25-35 min each:
#   on     r6, the three flags on, GSM8K 400 (>= 0.98), phases warm, profile@136K, load (multi-turn prefix reuse)
#   off    r6, flags off, no GSM8K, same phases (same-session baseline: r6 with flags off must equal r5)
#   on16k  `on` + --max-num-batched-tokens 16384 + ATOM_SCHED_PARTIAL_RESERVE_TOKENS=8192 (item 1), GSM8K 100
#   r5     src/atom-k31-tp8-prefill-r5, no GSM8K, same phases (optional: r6-off == r5 check)
# Pass (VERDICT + compare.txt): `on` GSM8K >= 0.98; no Traceback; profile-phase 8K step time within 1% of `off`; `load`
# new tok/s and cached tokens per request >= `off`; `on` logs the anchor line and nonzero checkpoints_superseded.
# on16k: full 16K steps <= 0.9 x 2 x the 8K step of `on` at similar context (else the 16K budget buys nothing),
# `Memory budget ... available_for_kv` logged (expect ~-3.5 GB/rank vs `on`), no fallback/refusal warnings.
# The solo planner always sets HSA_NO_SCRATCH_RECLAIM=1 (solo_prefill_plan.py), so it cannot A/B that env.
# Stop between arms: touch runs/R6_VALIDATE_STOP.
set -eo pipefail
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
for v in RUNNER IP; do [ -n "${!v}" ] || { echo "validate.sh: $v is required"; exit 2; }; done
R6TREE=${R6TREE:-$W/src/atom-k31-tp8-prefill-r6-4372}
R5TREE=${R5TREE:-$W/src/atom-k31-tp8-prefill-r5}
OVERRIDE=${OVERRIDE:-$W/overrides/nightly-tp8dcp8-1p2d-c64-d1bdiag.yaml}
FLAGS="ATOM_SCHED_ANCHOR_TIER_CHUNK=1 ATOM_SCHED_RETAIN_WAITING_PREFIX=1 ATOM_SCHED_DROP_SUPERSEDED_CKPT=1"
TIER='--kv-transfer-config={"kv_connector":"lmcache_offload","kv_role":"offload"}'
PDARGS=""; [ "${PD_ARGV:-1}" = 1 ] && PDARGS="--enforce-eager= --max-num-seqs=48"
PHASES=${PHASES:-"warm profile@PROF_CTX=136000 load@LOAD_CONC=16,LOAD_S=900"}
STAMP=$(date -u +%Y%m%dT%H%MZ)
for arm in ${*:-on off on16k}; do
  extra=""
  case $arm in
    on)    tree=$R6TREE; env="$FLAGS"; n=400 ;;
    off)   tree=$R6TREE; env=""; n=0 ;;
    on16k) tree=$R6TREE; env="$FLAGS ATOM_SCHED_PARTIAL_RESERVE_TOKENS=8192"; n=100
           extra="--max-num-batched-tokens=16384" ;;
    r5)    tree=$R5TREE; env=""; n=0 ;;
    *) echo "validate.sh: unknown arm $arm"; exit 2 ;;
  esac
  while ls runner/queue-$RUNNER/ | grep -q "\.\(running\|sh\)$"; do sleep 30; done
  [ -e runs/R6_VALIDATE_STOP ] && { echo "$(date -u +%T) runs/R6_VALIDATE_STOP present: stopping before $arm"; exit 3; }
  label=k31-tp8-prefill-r6-$arm
  echo "$(date -u +%T) start $arm: tree=$tree env='$env' GSM8K $n"
  TREE=$tree OVERRIDE=$OVERRIDE SERVER_ENV="$env" SERVER_ARGS="$TIER $PDARGS $extra" GSM8K_N=$n GSM8K_MIN=0.98 \
    AITER_OVERLAYS=$W/src/aiter-qr-rs-ag TP8_GEMM=1 PHASES="$PHASES" \
    bash notes/tp8dcp8/validate/solo_prefill.sh $label
  sleep 20
  while ls runner/queue-$RUNNER/ | grep -q "solo-prefill-.*$label\.\(sh\|running\)$"; do sleep 30; done
  echo "$(date -u +%T) done $arm: $(tail -1 $(ls -td runs/*_$label | head -1)/VERDICT 2>/dev/null)"
  sleep 60
done
# Compare the arms of this invocation (login node, stdlib only, streams the server logs).
python3 -I - "$STAMP" > runs/prefill_r6_validate_compare_$STAMP.txt 2>&1 <<'EOF' || true
import glob, json, os, re, statistics, sys
stamp = sys.argv[1]
W = "/shared_nfs/rbrugaro/infx_k31_atom/runs"
for arm in ("on", "off", "on16k", "r5"):
    dirs = sorted(d for d in glob.glob(f"{W}/*_k31-tp8-prefill-r6-{arm}") if os.path.basename(d) >= stamp)
    if not dirs:
        continue
    d = dirs[-1]
    out = {"run": os.path.basename(d)}
    v = open(f"{d}/VERDICT").read().strip().splitlines()[-1] if os.path.exists(f"{d}/VERDICT") else "no VERDICT"
    out["verdict"] = v
    for ph in ("profile", "load"):
        for f in glob.glob(f"{d}/bench/*/{ph}.json"):
            j = json.load(open(f))
            if ph == "load":
                log = j.get("log", [])
                cached = [r["cached"] for r in log if r.get("cached") is not None]
                out["load"] = {k: j.get(k) for k in ("requests", "new_tok_s", "mean_prompt", "seconds")}
                out["load"]["mean_cached"] = round(statistics.mean(cached)) if cached else None
                out["load"]["mean_s"] = round(statistics.mean(r["s"] for r in log), 3) if log else None
            else:
                out["profile_req_s"] = [j.get(k, {}).get("s") for k in ("req", "req2") if isinstance(j.get(k), dict)]
    steps, anchor, last_ckpt, tb = [], None, None, 0
    log = f"{d}/solo0/server.log"
    if os.path.exists(log):
        with open(log, errors="replace") as fh:
            for line in fh:
                if "STEP-PROF" in line:
                    m = re.search(r"toks=(\d+).*?step_ms=([\d.]+)", line)
                    if m and int(m.group(1)) >= 8000:  # full 8K or 16K steps
                        steps.append(float(m.group(2)))
                elif "ATOM_SCHED_ANCHOR_TIER_CHUNK" in line or "floored to the CPU tier" in line:
                    anchor = line.strip()[:220]
                elif "state checkpoints:" in line:
                    last_ckpt = line
                elif "Traceback" in line:
                    tb += 1
                elif "available_for_kv" in line and "kv_gb" not in out:
                    m = re.search(r"available_for_kv=([\d.]+)", line)
                    out["kv_gb"] = float(m.group(1)) if m else line.strip()[-120:]
    out["full_steps"] = len(steps)
    out["full_step_tokens_note"] = "16K steps in on16k" if arm == "on16k" else "8K steps"
    out["full_step_ms_median"] = round(statistics.median(steps), 1) if steps else None
    out["anchor_line"] = anchor
    out["tracebacks"] = tb
    if last_ckpt:
        out["ckpt"] = {k: int(v) for k, v in re.findall(r"(checkpoints_\w+|supersede_landings)=(\d+)", last_ckpt)}
    print(json.dumps(out, indent=1))
EOF
echo "$(date -u +%T) compare: runs/prefill_r6_validate_compare_$STAMP.txt"
