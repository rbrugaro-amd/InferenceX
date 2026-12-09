# gsm8k.py HOST:PORT N OUTJSON -- GSM8K test, 5-shot, greedy, /v1/completions (stop at "Question:"), answers parsed like
# sglang few_shot_gsm8k (last integer). Accuracy check of a serving stack against itself (fused vs unfused MoE), not a score.
import json, re, sys, time, concurrent.futures as cf, urllib.request
import pyarrow.parquet as pq
ep, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
D = "/shared_nfs/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/"
train = pq.read_table(D + "train-00000-of-00001.parquet").to_pylist(); test = pq.read_table(D + "test-00000-of-00001.parquet").to_pylist()
num = lambda s: (lambda m: int(m[-1]) if m else None)(re.findall(r"-?\d+", s.replace(",", "")))
shots = "".join(f"Question: {t['question']}\nAnswer: {t['answer']}\n\n" for t in train[:5])
def one(i):
    q = test[i]; body = json.dumps({"model": __import__("os").environ["SERVED_MODEL_NAME"], "prompt": shots + f"Question: {q['question']}\nAnswer:",
        "max_tokens": 384, "temperature": 0, "stop": ["Question:", "\n\n\n"]}).encode()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://{ep}/v1/completions", body, {"Content-Type": "application/json"}), timeout=1200))
        txt = r["choices"][0]["text"]; pred = num(txt.split("####")[-1]) if "####" in txt else num(txt)
        return {"i": i, "ok": pred == num(q["answer"].split("####")[-1]), "pred": pred, "text": txt[-120:]}
    except Exception as e:
        return {"i": i, "ok": False, "error": str(e)[:160]}
t0 = time.time()
with cf.ThreadPoolExecutor(64) as ex: res = list(ex.map(one, range(n)))
acc = sum(r["ok"] for r in res) / n; err = sum("error" in r for r in res)
print(f"gsm8k 5-shot greedy: {acc:.4f} on {n} ({err} request errors) in {time.time()-t0:.0f}s")
json.dump(res, open(out, "w"), indent=1)
