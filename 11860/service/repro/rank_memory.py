import json
import re
import threading
import time
from pathlib import Path

import psutil
import pynvml as nv


class RankMemorySampler:
    def __init__(self, physical_devices, server_pid, directory):
        self.ids = list(map(int,physical_devices.split(',')))
        self.owner = psutil.Process(server_pid)
        self.directory = Path(directory)
        self.done = threading.Event()
        self.error = None
        self.samples = []
        self.labels = {}

    def __enter__(self):
        self.thread = threading.Thread(target=self._collect,daemon=True)
        self.thread.start()
        return self

    def __exit__(self,*exc):
        self.done.set()
        self.thread.join(timeout=10)
        samples_path=self.directory/'rank-memory-samples.jsonl'
        with samples_path.open('w') as handle:
            for sample in self.samples:
                handle.write(json.dumps(sample)+'\n')
        requests_path=self.directory/'raw-requests.json'
        requests=json.loads(requests_path.read_text()) if requests_path.exists() else []
        def summary(samples):
            values=[]
            for index,physical in enumerate(self.ids):
                dev=[row['devices'][index] for row in samples]
                pids={key for d in dev for key in d['owned_pid_bytes']}
                values.append(dict(logical_device=index,physical_device=physical,device_sampled_peak_bytes=max((d['device_used_bytes'] for d in dev),default=None),owned_processes_sampled_peak_bytes=max((sum(d['owned_pid_bytes'].values()) for d in dev if d['owned_pid_bytes']),default=None),worker_pid_sampled_peak_bytes={key:max(d['owned_pid_bytes'].get(key,0) for d in dev) for key in sorted(pids)}))
            return values
        windows=[]
        all_measured=[]
        for req in requests:
            start=req['start_perf_counter_s']
            selected=[row for row in self.samples if start<=row['ts_perf_counter_s']<=start+req['latency_s']]
            windows.append(dict(request_index=req['request_index'],count=len(selected),peak=summary(selected)))
            all_measured.extend(selected)
        result=dict(interval_seconds=0.25,window='request start/latency from same-host monotonic clock; measured requests exclude warmup',samples=len(self.samples),matched_measured_samples=len(all_measured),aggregation='NVML bytes sampled; owned process sums are distinct from entire GPU usage',error=self.error,owner_pid=self.owner.pid,worker_rank_labels=self.labels,per_request=windows,per_device_measured_peak=summary(all_measured))
        (self.directory/'rank-memory.json').write_text(json.dumps(result,indent=2)+'\n')

    def _collect(self):
        try:
            nv.nvmlInit()
            handles=[nv.nvmlDeviceGetHandleByIndex(i) for i in self.ids]
            while not self.done.is_set():
                ts=time.perf_counter()
                children={p.pid:p for p in self.owner.children(recursive=True)}
                children[self.owner.pid]=self.owner
                devices=[]
                for handle in handles:
                    used=nv.nvmlDeviceGetMemoryInfo(handle).used
                    owned={}
                    for proc in nv.nvmlDeviceGetComputeRunningProcesses(handle):
                        if proc.pid not in children: continue
                        value=proc.usedGpuMemory
                        if not isinstance(value,int) or value<0 or value>=2**63: continue
                        key=str(proc.pid);owned[key]=value
                        if key not in self.labels:
                            try: title=' '.join(children[proc.pid].cmdline())
                            except (psutil.AccessDenied,psutil.NoSuchProcess): title=''
                            label=re.search(r'DiffusionWorker(?:_[A-Za-z]+[0-9]+)+',title)
                            self.labels[key]=label.group(0) if label else None
                    devices.append(dict(device_used_bytes=used,owned_pid_bytes=owned))
                self.samples.append(dict(ts_perf_counter_s=ts,devices=devices))
                self.done.wait(max(0.,0.25-(time.perf_counter()-ts)))
        except Exception as exc:
            self.error=f'{type(exc).__name__}: {exc}'
        finally:
            try: nv.nvmlShutdown()
            except Exception: pass
