#!/usr/bin/env python3
"""Preflight or explicitly run three matched policies; never overwrite a run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-list", type=Path, required=True)
    p.add_argument("--mode", choices=("default", "language"), default="default")
    p.add_argument("--trace", default="input_32_8.csv")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--run", action="store_true", help="explicitly launch simulations")
    args = p.parse_args()
    args.output = args.output.resolve()
    config = ROOT / "configs/systolic_ws_128x128_c4_booksim2_big_model.json"
    model_list = args.model_list.resolve()
    models = json.loads(model_list.read_text())["models"]
    inputs = [config, model_list]
    for model in models:
        name = model["name"]
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("model name must be a plain directory name")
        inputs.append(ROOT / "models" / ("language_models" if args.mode == "language" else name)
                      / (name + (".json" if args.mode == "language" else ".onnx")))
    if args.mode == "language":
        if Path(args.trace).name != args.trace:
            raise ValueError("trace must be a filename under traces/")
        inputs.append(ROOT / "traces" / args.trace)
    inputs.extend([ROOT / "configs/ramulator2_configs/HBM2.yaml",
                   ROOT / "configs/booksim2_configs/fly_c64_m16.icnt"])
    binary = ROOT / "build/bin/Simulator"
    missing = [str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name
               for path in inputs + [binary] if not path.is_file()]
    command = [str(binary), "--config", str(config), "--models_list", str(model_list),
               "--mode", args.mode]
    if args.mode == "language":
        command += ["--trace_file", args.trace]
    manifest = {"policy_semantics": "schema 4: no forced minimum-OFF interval; wake delays retained",
                "command": command, "missing": missing, "sha256": {}}
    for path in inputs + [binary]:
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            manifest["sha256"][str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name] = digest.hexdigest()
    print(json.dumps(manifest, indent=2))
    if not args.run:
        return 0  # A preflight can report missing model/binary inputs without running.
    if missing:
        raise ValueError("missing inputs; see preflight")
    if binary.stat().st_mtime < max(path.stat().st_mtime for path in (ROOT / "src").rglob("*")
                                   if path.suffix in (".cc", ".h")):
        raise ValueError("binary predates source; rebuild before running")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("ONNXSIM_")}
    env["ONNXIM_HOME"] = str(ROOT)
    for policy in ("always_on", "regate", "ours"):
        env["ONNXSIM_SHARED_SA_POLICY"] = policy
        with (args.output / f"{policy}.log").open("w") as stream:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        (args.output / f"{policy}.status").write_text(str(result.returncode) + "\n")
        if result.returncode:
            raise RuntimeError(f"{policy} failed; inspect its log")
    subprocess.run([sys.executable, str(ROOT / "power_model/shared_sa_comparison.py"),
                    "--always-on-log", str(args.output / "always_on.log"),
                    "--regate-log", str(args.output / "regate.log"),
                    "--ours-log", str(args.output / "ours.log"),
                    "--expected-cores", "4", "--output", str(args.output / "comparison.json")],
                   cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
