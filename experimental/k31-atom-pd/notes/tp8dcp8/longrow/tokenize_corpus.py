"""tokenize_corpus.py <text> <out.json>: the Kimi-K3.1 token ids of a text corpus (AIPerf's Shakespeare, the corpus the
AgentX weka loader slices 64-token blocks from), for longmix_bench.py's MIX_CORPUS. Run in the nightly image."""
import json, sys
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("/shared_nfs/huggingface_models/Kimi-K3.1-Pro", trust_remote_code=True)
ids = tok.encode(open(sys.argv[1], encoding="utf-8").read(), add_special_tokens=False)
json.dump(ids, open(sys.argv[2], "w"))
print(f"{len(ids)} tokens")
