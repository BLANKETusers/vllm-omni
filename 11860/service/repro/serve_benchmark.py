import json
from importlib.metadata import version
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import tempfile

import requests
import yaml

root = Path(__file__).resolve().parents[1]
base = root/"upstream-check"; candidate = root/"pr4"
model = str(Path("/data/models/hub/models--tencent--HunyuanImage-3.0-Instruct/snapshots/2ec2c78bee7d4b94157341fba86c4c2c7b1858b2"))
cache = tempfile.mkdtemp(prefix="vllm-omni-pr11860-triton-",dir="/tmp")
os.environ["TRITON_CACHE_DIR"] = cache
output = root/"e2e"/time.strftime("%Y%m%d-%H%M%S")
output.mkdir()
assert Path(model,"config.json").is_file()
print("output",output,flush=True)
visible=os.environ["CUDA_VISIBLE_DEVICES"]
assert len(set(visible.split(",")))==4 and version("vllm")=="0.35.0"
machine=subprocess.check_output(["nvidia-smi","--id="+visible,"--query-gpu=index,uuid,name,driver_version,memory.total,compute_cap","--format=csv"],text=True)
(output/"environment.json").write_text(json.dumps(dict(visible_devices=visible,nvidia_smi=machine,model=model,triton_cache="private local /tmp, common to all arms",versions={name:version(name) for name in ("vllm","torch","diffusers","flashinfer-python")},python=sys.executable),indent=2))

prompts = ["A red ceramic teapot beside a cream cup on a wooden table, daylight, photograph.",
           "A yellow city bicycle beside a blue painted wall, photograph.",
           "A blue heron standing in a green marsh at dawn, photograph."]
dataset = output/"requests.jsonl"
request_rows = [dict(prompt=text, width=1024, height=1024, num_inference_steps=8, seed=34+i) for i,text in enumerate(prompts)]
request_rows = request_rows * 2
dataset.write_text("".join(json.dumps(row) + "\n" for row in request_rows))
arms = [(1,"native"),(1,"K4"),(4,"K4Graph"),(4,"K4"),(4,"native"),(1,"K4Graph")]

def run(p,name,diagnostic=False):
    repo=base if name=="native" else candidate
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    assert head == ("4fcbae0d9e6fc2e1383c0540ed711b48dcee694b" if name=="native" else "cf70089a87dd00dcab2b7c2db2bafee8a278c62b")
    folder = output/(f"diagnostic-P{p}-{name}" if diagnostic else f"P{p}-{name}")
    folder.mkdir()
    cfg=yaml.safe_load((repo/"vllm_omni/deploy/hunyuan_image3_dit.yaml").read_text())
    stage=cfg["stages"][0]
    cfg["trust_remote_code"] = True
    stage["trust_remote_code"] = True
    assert stage["devices"] == "0,1,2,3" and stage["parallel_config"]["tensor_parallel_size"] == 4
    assert len(set(os.environ["CUDA_VISIBLE_DEVICES"].split(","))) == 4
    stage["enforce_eager"]=False
    stage["vae_use_tiling"]=True
    stage["enable_diffusion_pipeline_profiler"]=True
    stage["parallel_config"]["vae_patch_parallel_size"]=p
    if name != "native":
        stage["vae_tile_batch_size"]=4
        stage["vae_tile_graph"]=name=="K4Graph"
    if diagnostic:
        (folder/"traces").mkdir()
        stage["profiler_config"] = dict(profiler="torch",torch_profiler_dir=str(folder/"traces"),torch_profiler_with_stack=True,torch_profiler_use_gzip=True,torch_profiler_dump_cuda_time_total=False)
    config=folder/"deploy.yaml";config.write_text(yaml.safe_dump(cfg,sort_keys=False))
    with socket.socket() as s:
        s.bind(("127.0.0.1",0)); port=s.getsockname()[1]
    url=f"http://127.0.0.1:{port}"
    cmd=[sys.executable,"-m","vllm_omni.entrypoints.cli.main","serve",model,"--omni","--trust-remote-code","--stage-init-timeout","1200","--init-timeout","1500","--deploy-config",str(config),"--host","127.0.0.1","--port",str(port)]
    bench=[sys.executable,str(root/"e2e"/"client.py"),"--return-stage-metrics","--base-url",url,"--model",model,"--task","t2i","--dataset","custom","--dataset-path",str(dataset),"--num-prompts",str(len(request_rows)),"--warmup-requests","1","--warmup-num-inference-steps","8","--max-concurrency","1","--output-file",str(folder/"metrics.json"),"--save-dir",str(folder/"images")]
    (folder/"commands.json").write_text(json.dumps(dict(head=head,server=cmd,client=bench),indent=2))
    env=dict(os.environ,PYTHONPATH=str(repo),VLLM_LOGGING_COLOR="0",PR4_RAW_REQUESTS=str(folder/"raw-requests.json"))
    with (folder/"server.log").open("w") as serverlog:
        proc=subprocess.Popen(cmd,cwd=repo,env=env,stdout=serverlog,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            for _ in range(800):
                if proc.poll() is not None: raise RuntimeError(f"server exited {proc.returncode}")
                try:
                    if requests.get(url+"/health",timeout=1).ok: break
                except requests.RequestException: pass
                time.sleep(2)
            else: raise RuntimeError("server startup timeout")
            if diagnostic:
                from check_graph import profile_one
                result = profile_one(url,model,prompts[0],folder)
                print("diagnostic",p,"VAE submit graph launches",result["vae_submit_graph_launches"],flush=True)
                return
            from rank_memory import RankMemorySampler
            with RankMemorySampler(visible, proc.pid, folder), (folder/"benchmark.log").open("w") as log:
                subprocess.run(bench,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900,check=True)
            data=json.loads((folder/"metrics.json").read_text())
            assert data["completed_requests"]==len(request_rows) and data["failed_requests"]==0,data
            assert len(list((folder/"images").glob("*.png"))) == len(request_rows)
            assert len(json.loads((folder/"raw-requests.json").read_text())) == len(request_rows)
            if name!="native":
                logs=(folder/"server.log").read_text(errors="replace")
                marker = "Hunyuan VaeTileRunner prepared: K=4 graph=" + str(name=="K4Graph")
                records = [line for line in logs.splitlines() if marker in line]
                (folder / "runner-preparation.log").write_text("\n".join(records) + "\n")
                assert records, f"missing requested VAE runner in {name}: {marker}"
            for key in ["latency_mean","latency_p99","throughput_qps","peak_memory_mb_max"]:
                print(key,data.get(key),flush=True)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try: proc.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait(timeout=30)

bad=[]
for p,name in arms:
    print("START",p,name,time.strftime("%H:%M:%S"),flush=True)
    try: run(p,name)
    except Exception as e:
        bad.append((p,name,str(e)))
        print("failed",bad[-1],flush=True)
        if len(bad)>=2 and len(bad)==arms.index((p,name))+1: break
(output/"failures.json").write_text(json.dumps(bad,indent=2))
subprocess.run([sys.executable,str(root/"e2e"/"compare_outputs.py"),str(output)],check=True)
diagnostics=[]
if not bad:
    for p in (1,4):
        try:
            run(p,"K4Graph",diagnostic=True)
        except Exception as exc:
            diagnostics.append(dict(P=p,error=f"{type(exc).__name__}: {exc}"))
            print("diagnostic unavailable",p,exc,flush=True)
(output/"diagnostic-errors.json").write_text(json.dumps(diagnostics,indent=2))
sys.exit(bool(bad))
