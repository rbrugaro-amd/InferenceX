"""agentx_prompts.py <out.json> [n] [ctx_lo] [ctx_hi]: AgentX-like decode-bench prompts, as token ids.

AgentX (aiperf --public-dataset semianalysis_cc_traces_weka_062126) rebuilds each request from its trace's hash_ids
with aiperf's ``coding`` corpus: every 64-token block is a window of a pool of templated coding content (code, tool
output, diffs, errors, configs, user requests; ``CodingContentGenerator``). This script uses that generator itself, with
the Kimi-K3.1 tokenizer, so the bench's prompts carry the same content as the P/D run's (the routing of a decode step
depends on the context and the tokens it generates, not on the request lengths alone).

Request i gets ctx_i tokens, ctx_i spread evenly over [ctx_lo, ctx_hi], as fresh hash blocks (no prefix shared
between requests, as in the 100K random-id bench). Run with the AgentX runtime venv (aiperf + transformers):
  scratch/agentx-rt-login/venv/bin/python -I driver/ppbench/agentx_prompts.py runs/k2bw/agentx_prompts.json 24
"""

import json
import sys
import time

from aiperf.common import random_generator as rng
from aiperf.common.tokenizer import Tokenizer
from aiperf.config.dataset.content import PromptConfig
from aiperf.dataset.generator.coding_content import CodingContentGenerator

MODEL = "/shared_nfs/huggingface_models/Kimi-K3.1-Pro"
BLOCK = 64

out = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 24
lo = int(sys.argv[3]) if len(sys.argv) > 3 else 100_000
hi = int(sys.argv[4]) if len(sys.argv) > 4 else 140_000
t0 = time.time()
rng.init(42)
tok = Tokenizer.from_pretrained(MODEL, trust_remote_code=True)
gen = CodingContentGenerator(config=PromptConfig(), tokenizer=tok)
print(f"pool {len(gen._tool_pool)} tokens in {time.time() - t0:.1f}s", flush=True)
prompts, hid = [], 10_000_000
for i in range(n):
    ctx = lo + (hi - lo) * i // max(1, n - 1)
    nb = -(-ctx // BLOCK)
    ids = gen._build_token_sequence(ctx, list(range(hid, hid + nb)), BLOCK)
    hid += nb
    prompts.append(ids)
json.dump({"model": MODEL, "corpus": "aiperf coding (CodingContentGenerator)", "block": BLOCK,
           "ctx": [len(p) for p in prompts], "prompts": prompts}, open(out, "w"))
print(f"{n} prompts, ctx {min(len(p) for p in prompts)}..{max(len(p) for p in prompts)}, {time.time() - t0:.1f}s")
print("sample:", repr(tok.decode(prompts[0][:200])[:600]))
