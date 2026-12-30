#!/usr/bin/env python3
"""Explicit Docker-compatible ResNet-18 policy and idleness validation (Python 3.8+)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    binary = ROOT / "build/bin/Simulator"
    config = ROOT / "configs/systolic_ws_128x128_c4_booksim2_big_model.json"
    model_list = ROOT / "power_model/workload_suite/model_lists/resnet18_1.json"
    paths = [binary, config, model_list, ROOT / "models/resnet18/resnet18.onnx",
             ROOT / "src/SystolicWS.cc", ROOT / "src/SystolicWS.h",
             ROOT / "power_model/shared_sa_comparison.py",
             ROOT / "configs/ramulator2_configs/HBM2.yaml",
             ROOT / "configs/booksim2_configs/fly_c64_m16.icnt"]
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in paths}
    command = [str(binary), "--config", str(config),
               "--models_list", str(model_list), "--mode", "default"]
    manifest = {"scope": "ResNet-18 batch 1, schema-4 no-lockout validation",
                "sha256": hashes, "command": command}
    print(json.dumps(manifest, indent=2), flush=True)
    if not args.run:
        return
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("ONNXSIM_")}
    env["ONNXIM_HOME"] = str(ROOT)
    for policy in ("always_on", "regate", "ours", "idleness"):
        selected_env = dict(env)
        if policy == "idleness":
            selected_env["ONNXSIM_SA_REGION_PROFILE"] = "1"
            selected_env["ONNXSIM_SA_REGION_SIZES"] = "8,16,32,64,128"
        else:
            selected_env["ONNXSIM_SHARED_SA_POLICY"] = policy
        print("Starting " + policy, flush=True)
        with (output / (policy + ".log")).open("w") as stream:
            result = subprocess.run(command, cwd=str(ROOT), env=selected_env,
                                    stdout=stream, stderr=subprocess.STDOUT)
        (output / (policy + ".status")).write_text(str(result.returncode) + "\n")
        if result.returncode:
            raise RuntimeError(policy + " failed; inspect its log")
        print("Completed " + policy, flush=True)
    subprocess.run([sys.executable, str(ROOT / "power_model/shared_sa_comparison.py"),
                    "--always-on-log", str(output / "always_on.log"),
                    "--regate-log", str(output / "regate.log"),
                    "--ours-log", str(output / "ours.log"), "--expected-cores", "4",
                    "--output", str(output / "comparison.json")], check=True, cwd=str(ROOT))
    with (output / "idleness.json").open("w") as stream:
        subprocess.run([sys.executable, str(ROOT / "power_model/summarize_sa_region_profile.py"),
                        str(output / "idleness.log"), "--expected-cores", "4"],
                       check=True, stdout=stream, cwd=str(ROOT))
    print("Validation completed: " + str(output), flush=True)


if __name__ == "__main__":
    main()
