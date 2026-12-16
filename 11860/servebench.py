"""Single-host HTTP server benchmark. Run in a scheduled CUDA environment."""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests
import yaml

root = Path(os.environ["ROOT"])
model = os.environ["CKPT"]
p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--arms", default="native,k4g,k1g,native2")
p.add_argument("--quant", default="none")
p.add_argument("--passes", type=int, default=2)
p.add_argument("--samples", type=int, default=5)
p.add_argument("--warm", type=int, default=2)
args = p.parse_args()
run = root / args.name
run.mkdir(exist_ok=False)
devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
tp = len(devices)
assert tp in (1, 2, 4)
(run / "manifest.json").write_text(
    json.dumps(
        {
            "commit": os.environ["OMNI_SHA"],
            "snapshot": Path(model).name,
            "tp": tp,
            "vae_pp": 1,
            "args": vars(args),
        },
        indent=2,
    )
)
print("start", time.ctime(), tp, os.environ["OMNI_SHA"], args, flush=True)


def get_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def launch(arm):
    dest = run / arm
    dest.mkdir()
    config = yaml.safe_load(
        Path("vllm_omni/deploy/hunyuan_image3_dit.yaml").read_text()
    )
    config.pop("platforms", None)
    config["trust_remote_code"] = True
    stage = config["stages"][0]
    k = int(arm[1]) if arm.startswith("k") else 1
    graph = arm.endswith("g")
    stage.update(
        devices=",".join(map(str, range(tp))),
        vae_use_tiling=True,
        vae_tile_batch_size=k,
        vae_tile_graph=graph,
        trust_remote_code=True,
    )
    stage["parallel_config"].update(
        tensor_parallel_size=tp,
        enable_expert_parallel=tp > 1,
        vae_patch_parallel_size=1,
    )
    deploy = dest / "stage.yaml"
    deploy.write_text(yaml.safe_dump(config, sort_keys=False))
    port = get_port()
    address = f"http://127.0.0.1:{port}"
    command = [
        sys.executable,
        "-m",
        "vllm_omni.entrypoints.cli.main",
        "serve",
        model,
        "--omni",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--deploy-config",
        str(deploy),
        "--trust-remote-code",
        "--vae-use-tiling",
        "--enforce-eager",
        "--enable-diffusion-pipeline-profiler",
        "--stage-init-timeout",
        "1200",
        "--init-timeout",
        "1500",
    ]
    if graph:
        command.append("--vae-tile-graph")
    if k > 1:
        command.extend(["--vae-tile-batch-size", str(k)])
    if args.quant != "none":
        command.extend(["--quantization", args.quant])
    (dest / "command.json").write_text(json.dumps(command))
    print("launch", arm, address, time.ctime(), flush=True)
    with open(dest / "server.log", "wb") as log:
        code = root / "observed"
        env = dict(
            os.environ, PYTHONPATH=str(code) + os.pathsep + os.environ["PYTHONPATH"]
        )
        proc = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=code,
            env=env,
        )
    try:
        t = time.monotonic()
        session = requests.Session()
        session.trust_env = False
        while time.monotonic() - t < 1500:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited code {proc.returncode}")
            try:
                if session.get(address + "/health", timeout=3).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        else:
            raise TimeoutError("server startup")
        print("ready", arm, round(time.monotonic() - t, 1), time.ctime(), flush=True)
        from eclient import measure

        measure(session, address, model, dest, args)
        (dest / "complete").write_text("OK")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=70)
            except subprocess.TimeoutExpired:
                pass
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        time.sleep(4)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=15)
        print("stopped", arm, time.ctime(), flush=True)


if __name__ == "__main__":
    for arm in args.arms.split(","):
        launch(arm)
    print("E2E_DONE", flush=True)
