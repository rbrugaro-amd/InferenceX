import json
import sys

path = sys.argv[1]
plan = json.load(open(path))
node = next(n for n in plan["nodes"] if n["name"] == "decode0")
# decode0 runs the FlyDSL sparse MLA and the FP8 AttnRes input; decode1 is the control.
node["env"].update({"ATOM_K3_DSA_FLYDSL_MLA": "fp8pv", "ATOM_K3_AKR_ATTNRES_INPUT_FP8": "1"})
json.dump(plan, open(path, "w"), indent=1)
