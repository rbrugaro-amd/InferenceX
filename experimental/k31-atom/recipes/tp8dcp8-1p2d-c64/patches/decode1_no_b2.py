import json
import sys

path = sys.argv[1]
plan = json.load(open(path))
node = next(n for n in plan["nodes"] if n["name"] == "decode1")
# decode1 keeps the bundle1 decode kernels so the run compares the bundle2 kernels on decode0 against it.
for key in ("ATOM_K3_DSA_FLYDSL_MLA", "ATOM_K3_AKR_ATTNRES_INPUT_FP8"):
    node["env"].pop(key, None)
json.dump(plan, open(path, "w"), indent=1)
