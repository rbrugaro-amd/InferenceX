# Kimi-K3.1 ATOM P/D on MI355X (Spur) — workspace snapshot

Copy of /shared_nfs/rbrugaro/infx_k31_atom (2026-12-09): Spur drivers (`driver/`), run overrides (`overrides/`), notes and
results (`notes/`, start with `notes/MORNING_SUMMARY_2026-12-09.md`), overlays (`src/overlay-*`, built from the ATOM
branches below), tuned aiter tables (`src/gemm-k31-*`, `src/moe-k31-prefill/*`) and aiter overlays (`src/aiter-*`).
Run logs, traces, scratch and binaries are not included (they stay on /shared_nfs).

Code branches:
- ATOM: rbrugaro-amd/ATOM, branches `infx/k31-*` (prefill full stack: `infx/k31-kda-conv1d-tiles`, stacked on
  `-sched` <- `-mla` <- `-dsa` <- `infx/k31-dspark-ep-prefill`; decode: `infx/k31-dspark-ep-decode-d1`).
- aiter: rbrugaro-amd/aiter, branches `infx/megamoe-internode-decode(-img)`, `infx/d1-gemm-strided-a`,
  `infx/k31-mxmoe-onepass(-t192)`.
Branch -> commit -> overlay map: `bundles/INDEX.md`, `notes/UPSTREAM_TRACKER.md`.
