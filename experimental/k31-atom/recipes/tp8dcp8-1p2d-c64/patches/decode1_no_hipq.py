import json
import sys

path = sys.argv[1]
plan = json.load(open(path))
node = next(n for n in plan["nodes"] if n["name"] == "decode1")
# decode1 runs D1b's stream setup (no #2604 high-priority stream, default HW queues) against decode0's R13h setup.
for key in ("ATOM_HIGH_PRIORITY_COMPUTE_STREAM", "GPU_MAX_HW_QUEUES"):
    node["env"].pop(key, None)
json.dump(plan, open(path, "w"), indent=1)
print("decode1 env:", {k: v for k, v in node["env"].items() if "QUEUE" in k or "PRIORITY" in k})
