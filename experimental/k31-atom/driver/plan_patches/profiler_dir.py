#!/usr/bin/env python3
"""PLAN_PATCH: set ATOM_TORCH_PROFILER_DIR=/scratch/torch_prof/<run> on every server so /start_profile and
/stop_profile work mid-run (node scratch; the variable alone costs nothing outside a window: 30.04 vs 29.95 ms a step,
notes/DECODE_PROFILE_ROCM10.md). Windows are opened by launchers/trace_window.sh."""
import json
import sys
from pathlib import Path

plan_path = Path(sys.argv[1])
plan = json.loads(plan_path.read_text())
for node in plan["nodes"]:
    node["env"]["ATOM_TORCH_PROFILER_DIR"] = f"/scratch/torch_prof/{plan_path.parent.name}"
plan_path.write_text(json.dumps(plan, indent=1))
