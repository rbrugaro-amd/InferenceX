# Morning summary 2026-12-13 (Kimi-K3.1 ATOM vs vLLM, TP8/DCP8 1P2D C=64, 24 MI355X)

## Prefill hang: root-caused and fixed
- Cause: the DSA indexer's top-k exchange (`_dcp_prefill_exchange`, RCCL all-gather) ran on `alt_stream`, concurrent with
  main-stream collectives (aiter Lamport AR / allgather_vec / RCCL). Ranks ended up in different collectives -> deadlock.
  Evidence: R13-g1c stall dump (rocgdb dispatches differ per rank; TP7 two Lamport ARs on two HW queues) and flight
  recorder (first incomplete op = the [1102, 2048] int top-k all-gather, started on 8 ranks, completed on 2).
  runs/20261212T2251Z_k31-tp8dcp8-c64-r13g1c-1h/prefill0/{stall_dump,nccl_trace_rank_*}.
- Fix: prefill tree src/atom-k31-tp8-prefill-r6-1s (184cd1e17, env gate ATOM_DCP_INDEX_EXCHANGE_STREAM) with
  ATOM_DCP_INDEX_EXCHANGE_STREAM=0 + ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD=0. Cost ~1.5% prefill fwd; SDMA=0 guard
  (~30%) no longer needed.

## Results (client, AgentX C=64, 1 h)
| run | out tok/s | per GPU | p90 intvty | TTFT mean | status |
|---|---|---|---|---|---|
| vLLM repro | 2,701 | 112.5 | 102.89 | 2.63 s | ref |
| **R13h** | **2,421** | 100.9 | 90.05 | 4.03 s | **clean** (0/8,880 errors) |
| D1b | 2,531 (min 0-53) | 103.5 | 89.25 | 2.93 s | hung min 55 |
| R13-g1 / g2 | 2,347 / 2,316 | — | 94.4 / 94.97 | 5.95 / 6.43 s | clean, SDMA=0 |
| R11 | 2,409 | 100.4 | 87.78 | 4.05 s | clean |
Details: notes/RESULTS_R13G_2026-12-12.md. R13h run dir runs/20261213T0013Z_k31-tp8dcp8-c64-r13h-1h.
Gap to vLLM: -10.4% tok/s, p90 intvty -12.5%; mostly decode ITL (10.0 vs 9.13 ms) plus the TTFT burst tail.

## Not done
- No second R13h hour; decode step-by-B for R13h not computed. Nodes 109/202/163/136 expired 03:30 (servers SIGTERM).

## Next (when nodes return)
R13h as the baseline; decode items from notes/D1_GAP_ANALYSIS_2026-12-12.md (FP4 indexer + sparse-MLA decode, KDA
verify, host idle between steps); burst-aware prefill admission for the TTFT tail.
