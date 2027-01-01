#!/usr/bin/env python3
"""scripts/references.py RESULT.json...: writes src/references.json.

The app packs these results so that a first run has something to be compared
with. Use whole runs of the present benchmark version, made in the app itself
on a device in its normal state. Only what the ranking and Compare show is
kept: measured values, routes, commands, features and extensions, not diagnostics or pixel checks.
"""
import json
import pathlib
import re
import sys

root = pathlib.Path(__file__).resolve().parent.parent
version = int(re.search(r"BENCH_VERSION: u32 = (\d+);", (root / "src/score.rs").read_text())[1])
DEVICE = ("platform", "model", "os", "kernel", "cpu", "cpu_max_mhz", "gpu_max_mhz", "mem_max_mhz", "memory_mib", "native_resolution")
TEST = ("group", "status", "mode", "render_path", "hw_route", "value", "unit", "score", "fps", "passes", "seconds", "verified",
        "native", "commands", "features", "extensions")


def short(value):
    """Five digits are plenty for a measured number."""
    if isinstance(value, float):
        return float(f"{value:.5g}")
    if isinstance(value, dict):
        return {k: short(v) for k, v in value.items()}
    return value


results = []
for path in sys.argv[1:]:
    run = json.loads(pathlib.Path(path).read_text())
    if run["bench_version"] != version or run.get("stress") or len(run["tests"]) < 6:
        sys.exit(f"{path}: not a whole run of benchmark version {version}")
    if run["api_info"]["software_renderer"]:
        sys.exit(f"{path}: made by a software renderer")
    kept = {k: run[k] for k in ("schema", "app", "app_version", "bench_version", "reference", "ran_at", "api", "suite", "api_info", "verified")}
    kept["device"] = {k: run["device"][k] for k in DEVICE if k in run["device"]}
    kept["tests"] = {name: {k: short(test[k]) for k in TEST if k in test} for name, test in run["tests"].items()}
    results.append(kept)
results.sort(key=lambda r: (r["device"]["model"], r["api"], r["suite"]))
text = ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in results)
(root / "src/references.json").write_text(f"[\n{text}\n]\n")
print(f"{len(results)} results, {len(text) // 1024} KiB")
