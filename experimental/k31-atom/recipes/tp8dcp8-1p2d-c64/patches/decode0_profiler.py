import json
import sys

path = sys.argv[1]
plan = json.load(open(path))
node = next(n for n in plan["nodes"] if n["name"] == "decode0")
# Enables POST /start_profile on decode0 for one P/D-decode trace window; decode1 stays unprofiled.
node["env"]["ATOM_TORCH_PROFILER_DIR"] = "/logs/torch_prof"
json.dump(plan, open(path, "w"), indent=1)
