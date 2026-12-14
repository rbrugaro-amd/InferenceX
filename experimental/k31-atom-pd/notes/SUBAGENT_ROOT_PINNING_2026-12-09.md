# Subagent root pinning in atomesh dp_sticky (2026-12-09)

**Goal:** send AgentX subagent sessions to the same prefill (and decode DP rank) as their root session, so a shared
prefix hits that instance's GPU/CPU cache instead of missing on another instance.

**Short answer:**
- Upstream already does this. ATOM #4088 (merged 2026-12-05, `a97819c8c`) makes `dp_sticky` place a new session on
  the worker of the session named in `X-Dynamo-Parent-Session-ID`. Our client already sends that header.
- Our router binary predates it, so it ignores the header.
- One gap in #4088 matters for AgentX replays: a subagent whose parent has not sent a request yet gets no placement
  help. In the C=512 run, 59% of subagent sessions started that way. I added a small follow-up for it.
- No client change is needed. Nothing is deployed yet: the Rust code is **not compiled** (no toolchain on the login
  node, and the nodes were read-only for this task). See "How to enable".

## 1. On the wire today

**Client** (agentx-harness 1.0.14 = aiperf, `aiperf/transports/base_transports.py`):

| header | value | sent when |
|---|---|---|
| `X-Correlation-ID` | session correlation id (one per root or subagent conversation) | always |
| `X-Session-Affinity` | same | default on (`AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID`) |
| `X-Session-ID` | same | `AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true` (our recipe, vLLM #5313 recipe) |
| `X-Dynamo-Session-ID` | same | `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true` (our recipe, vLLM recipe) |
| `X-Dynamo-Parent-Session-ID` | **parent's correlation id**, only on subagent requests | same flag as above |

**Subagent identification in aiperf:**
- `BranchOrchestrator` / `weka_trace.py` emit every trace subagent as a **SPAWN** child (fresh context, not a FORK of
  the parent's messages) with `agent_depth=1`, `parent_correlation_id` and `root_correlation_id`.
- No root id goes on the wire, and nothing goes in the body.
- In the C=512 records, all 985 subagent requests have `parent_correlation_id == root_correlation_id` (depth is always
  1). So the parent header **is** the root id for this workload.
- Exception: background "pre-session" children dispatched before their root exists carry no parent
  (`dispatch_pre_session_branches`). None appear in the C=512 records.

**Router.** The binary is `/usr/local/bin/atomesh` in `infx-k31-atom-prefill:main-pp`.
- The `src/...:line` numbers in its log match the endpoints prefill tree `23e424bc5` (mesh ≈ upstream `c543d1bdf`,
  2026-11-28).
- `ROUTER_METADATA` `c7484314…` in plan.json comes from the master config, not from the binary.
- In that version, `dp_sticky` (`policies/dp_sticky.rs`):
  - The key is hard-coded to `x-session-id` (`header_utils::extract_sticky_routing_key`). There is no option for
    another key and no parent or root header.
  - A **new** session goes to the healthy worker with the **fewest live sessions**, with ties broken by load. It is
    a session table, not a hash. The session is then pinned until 120 min idle, or until its worker becomes
    unhealthy (`rebind`).
  - The same placement applies to the decode pool, keyed per `url@dp_rank`.
- The C=512 router log (2% sample) shows only the `new`, `hit` and `rebind` branches.

**Upstream main** (`47da54aeb`):
- `#3578` → `#3579`: a session table around an inner policy.
- `#4088`: `inherit`. A new session whose `x-dynamo-parent-session-id` names a session that is bound, not expired,
  has no failed request, and sits on a usable worker goes to that worker, in both the prefill and decode pools.
  - Bound: only while that worker holds at most `min live sessions + max(1, 10% of the mean)`.
  - Reported as `mesh_route_branch_total{branch="inherit"}`.
  - Always on for `dp_sticky`. There is no flag and no per-pool switch.
- `#4089`: new prefill sessions are placed by in-flight prefill tokens instead of session count. Optional
  `--dp-sticky-rebalance-factor`.
- Upstream reported +1.5% on DSV4.1 with 4 prefill ranks, within noise.

## 2. What the data says (C=512, 2P, `runs/20261209T1959Z_k31-2p-fullstack-gtttier-c512-1h`)

Scripts are in `notes/subagent_root_pinning/`. The C=512 input is `analysis/client_matched.json` (all 2,304 warmup
records matched to a prefill).

- **Volume:** 954 sessions, of which 416 are roots and **538 are subagents** (all depth 1).
  - Subagents sent 985 of 2,304 requests (43%) and 130M of 374M prompt tokens (35%).
  - Their *first* requests are 53M tokens (14%). These are mid-chain snapshot primers with a mean ISL of 98K.
- **Placement:**
  - 210 trees have subagents, and **102 of them ended up on both prefills**. The deep dive's "102 of 538 roots" is
    this same number.
  - Of the subagents whose root has a matched record, 102 sat on the same prefill as the root and 119 on a
    different one (317 unknown).
- **Parent not yet seen:** **320 of 538 subagents (59%) sent their first request before their parent sent any.**
  - The snapshot starts lanes inside a subagent fan-out, and the root waits on the join.
  - Sibling bursts: 191 singles, plus 78 bursts of 2-10 subagents starting within 5 s of each other.
  - Upstream #4088 alone does nothing for these subagents: the parent is unknown, so each subagent is placed
    independently.
- **What is actually shared:** measured on the trace corpus `cc-traces-weka-062126`, all 393 traces and 1,697
  subagent groups, with the block LCP of 64-token hash ids.
  - With the parent's preceding main request: **mean 163 tokens, p50 0**.
  - With an earlier sibling's first request in the same trace: **mean 27K tokens, p50 27.7K, p90 40.7K**. That is
    76% of a subagent's first prompt (mean 35K): the subagent system prompt and tools.
  - aiperf's cache-bust marker is per tree (`resolve_tree_marker`), so siblings keep this sharing in the replay.
  - So the benefit is **siblings sharing one instance**, not sharing the root's own prefix. Keying the tree on the
    root (or parent, which is the same here) gives exactly that.
- **Upper bound of the gain** (ideal per-session caching over the whole corpus):
  - Co-locating every subagent with its earlier siblings cuts uncached prefill tokens by **4.9%**: 926M → 880M.
  - With 2 prefills and independent placement, about half of that is lost today, so the gain is about **2.5% of
    prefill work at 2P**, and (N-1)/N × 4.9% at N prefills.
  - **At 1P (the C=64/C=192 layouts and vLLM's 1p2d_c64) the prefill gain is zero.** Only the decode DP-rank side
    can change.
- **Signal in the run** despite the LRU churn: the first turns of subagents that had an earlier sibling on the
  *same* prefill read 18.2% of ISL from cache (n=263). Those whose siblings were only on the *other* prefill read
  7.7% (n=65), and those with no earlier sibling 2.0% (n=210).

## 3. Options and choice

**(a) An existing option.** Upstream #4088 (+ `#3578`/`#3579`) is the existing mechanism, and the client already
sends its header. There is no CLI flag to set: rebuilding atomesh with #4088 turns it on for `dp_sticky`. It does
not cover the 59% of subagents whose parent is unseen.

**(b) Small atomesh change (done):** the reservation follow-up.
- When the inner policy places a new session whose parent names a session the table has **never seen**, the table
  *reserves* the parent key on the same worker.
- Later siblings inherit the reservation as they would a bound parent.
- The parent's own first request goes there as `inherit`. Both are subject to the same live-session bound.
- A reservation is not a live session (it is not counted) and expires with the TTL, after which the next subagent
  reserves again.
- A known parent (bound, expired or failed) is never reserved. A self-referencing parent is ignored. Compositions
  without `inherit_parent` are unchanged.
- I did **not** add an `X-Root-Session-ID`: here depth is always 1, so parent == root, and #4088 already chains
  nested subagents through their direct parent.

**(c) Client-side** (send the root id as `X-Session-ID` for subagents). Rejected:
- It would merge every subagent's session state into the root's on every router (Dynamo, SGLang, llm-d).
- It would break per-session `hit` accounting and the decode-side `x-session-id` stickiness.
- It lives in the external `agentx-harness` PyPI package, not in InferenceX, so it would not be an InferenceX change.
- InferenceX would not accept a benchmark-client change that only helps one router. It is also unnecessary: the
  parent header is already standard there (Dynamo uses it).

### Impacts

**Decode DP-rank balance:**
- #4088 inherits in the decode pool too: a subagent goes to its parent's decode rank (`url@rank`) within
  `min + max(1, 10% mean)` live sessions.
- At C=512 over 16 ranks (~32 sessions per rank), a fan-out of 10 subagents puts about 3-4 on the parent's rank, and
  the rest spread as `new`.
- The bound counts *live sessions*, not running sequences. With `max-num-seqs 8` per rank, a burst of 3-4 extra
  active subagents on one rank can queue there.
- Benefit on decode: with decode prefix reuse (0028, "suffix-only receive"), a subagent on a sibling's rank receives
  only the about 8K non-shared suffix instead of about 35K.
- If decode queueing shows up, a per-pool switch (inherit on prefill only) is the natural next upstream step. #4088's
  description already points to it once session affinity 3/4 and 4/4 (#3206/#3525) land. Not implemented.

**Prefill balance:** inherited sessions are pinned and, in #4089, excluded from rebalancing. The same bound applies.

**Comparability with vLLM AgentX (#5313, `kimik3.1/vllm/mi355x-fp4/agentx/disagg-variants.yaml`):**
- vLLM uses `vllm-router`. It uses `consistent_hash` for c8/c16, and `kv_aware` (prefix-overlap scoring,
  `kv-aware-session-affinity-ttl-secs: 1`) for `1p2d_c64`, `1p3d_c48` and `2p3d_c264`.
- `kv_aware` sends a subagent to the instance that already holds the most matching prefix, which is usually its
  siblings'. In effect it co-locates by content.
- So pinning subagents by parent brings atomesh closer to what vLLM's KV-aware router does. It does not give ATOM an
  edge vLLM lacks.
- I did not verify which key vLLM's `consistent_hash` uses (header or body).
- Both stacks use the same client env (`X_SESSION_ID` + `X_DYNAMO_SESSION_ID`), so the client is identical.

**InferenceX acceptability:** no client or recipe change is needed. When the ATOM recipe goes upstream, the existing
recipe comment "dp_sticky keys on X-Session-ID" could also mention that `X_DYNAMO_SESSION_ID` supplies the parent
header atomesh inherits from. I did not change the recipe: it is on `rbrugaro/kimik31-atom-pd-agentx`, which I was
told not to touch.

## 4. Branches and commits (ATOM clone `/shared_nfs/rbrugaro/infx_k31_atom/atom`, pushed to `fork` = rbrugaro-amd/ATOM)

| branch | worktree | content |
|---|---|---|
| `infx/mesh-dp-sticky-reserve-unknown-parent` | `scratch/upstream/wt-mesh-reserve-parent` | **Upstream PR candidate.** On origin/main `47da54aeb`: `0723ea0d5` feat(mesh): dp_sticky reserves an unseen parent on its first subagent's worker. Covers `session_affinity.rs`, 5 tests in `dp_sticky.rs`, and the `docs/metrics.md` `inherit` bullet. |
| `infx/mesh-dp-sticky-inherit-ep` | `scratch/mesh-inherit-ep` | **Deploy branch** on the image's mesh base `23e424bc5`: cherry-picks of `#3578` (`1829bf4c6`), `#3579` (`2e0dc00af`, an import-only conflict in `factory.rs` resolved), `#4088` (`8b24a2f57`), and the reservation commit `b10189a36` (adapted to the pre-#4089 table: no `inherited`/`prompt_tokens` fields). |

#4089 (load-aware prefill placement) is not in the deploy branch. It cherry-picks on top if wanted. The C=512 deep
dive found the two prefills token-balanced before the preemption, so I kept the change minimal.

**Not verified: neither branch has been compiled or tested.** `cargo test` / `cargo build` must run on a node (see
below). The cherry-picked upstream commits compiled upstream. My commit was written against the same code and
checked by reading, not by a compiler.

## 5. How to enable in the next run

1. **Build (about 10-20 min cold, 1-3 min incremental)** on any idle allocation:
   `q <role> build-atomesh < notes/subagent_root_pinning/build_atomesh.sh`
   - It runs the `policies::` unit tests and `cargo build --release --bin atomesh` inside `$IMG_PREFILL` (the image
     ships rustup and cargo from its own atomesh build), with a node-local target dir.
   - It writes `src/atomesh-inherit-ep/atomesh` (symlink to `atomesh.<rev>`, plus sha256).
   - If cargo has no cached registry in the image, the build needs crates.io access.
   - Do not run it on the login node or on a node serving a live run.
2. **Use the binary for the router only:**
   - The router container already mounts `/shared_nfs` and execs `plan.json["router"]`, so a different `argv[0]` is
     enough. No image rebuild or retag is needed.
   - The binary is linked against the image's libs because it was built in the same image.
   - Proposed one-line change in `driver/render.py` (not applied, since the driver is shared):
     ```python
     router = [os.environ.get("ATOMESH_BIN", "atomesh"), "launch", "--host", "0.0.0.0", ...]
     ```
   - Then launch with `ATOMESH_BIN=/shared_nfs/rbrugaro/infx_k31_atom/src/atomesh-inherit-ep/atomesh`.
3. **Router flags:** none new. Keep `--prefill-policy dp_sticky --decode-policy dp_sticky`. Inheritance and
   reservation are on for `dp_sticky`.
4. **Client:** unchanged. `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true` (already in the recipe) sends
   `X-Dynamo-Parent-Session-ID`. Without it, `inherit` never fires.
5. **Verify:**
   - `router/router.log` should show `branch="inherit"` on `mesh::route` lines.
   - `/metrics` `mesh_route_branch_total{policy="dp_sticky",branch="inherit"}` should be non-zero for both pools.
   - Rerun `c512_children.py` on the new `client_matched.json`: trees on both prefills should drop from 102/210
     toward about 0, except for siblings pushed out by the bound.
6. **Where it matters:** 2P (or more) runs only for the prefill side. At 1P, only the decode DP-rank placement
   changes. Watch per-rank decode queueing (`max-num-seqs 8`).

## Open questions

1. **Compile, test and deploy:** which allocation to use for the node build? None was free that was not part of
   the live run.
2. **Upstream:** open the reservation follow-up as an ATOM PR? It is built on #4088's table on main. Per the tracker
   rules it is one logical change with tests.
3. **Decode inheritance:** keep it on, as upstream does, or add a per-pool switch (prefill only) if decode ranks
   queue at `max-num-seqs 8`?
4. **#4089:** add it to the deploy branch for 2P runs (load-aware placement of new prefill sessions)?
5. **Expected gain is small:** at most about 2.5% of prefill work at 2P, and none at 1P. Is this worth a run slot
   before the bigger C=512 items (tier capacity, 3-4 prefills)?
