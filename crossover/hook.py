"""Measurement hook. Restart only idle pump threads between fully drained rounds."""

import importlib.machinery
import importlib.util
import os
import sys
import threading
import time
import types
import traceback
from pathlib import Path


def attach(module):
    cls = module.MultiprocDiffusionExecutor
    start = cls._start_result_pump

    def initialize(executor):
        states = [q._spin_condition for q in executor._result_mqs]
        normal = [s.busy_loop_s for s in states]
        assert normal == [1] * 4
        start(executor)

        def controller():
            root = Path(os.environ["SWITCH_DIR"])
            flag = root / "switch"
            ack = root / "ready"
            current = ""
            try:
                name = module.__name__ + "_base"
                spec = importlib.util.spec_from_file_location(
                    name,
                    Path(os.environ["BASE_TREE"])
                    / "vllm_omni/diffusion/executor/multiproc_executor.py",
                )
                base = importlib.util.module_from_spec(spec)
                sys.modules[name] = base
                spec.loader.exec_module(base)
                while True:
                    time.sleep(0.05)
                    if not flag.exists():
                        continue
                    req = flag.read_text().strip()
                    if not req or req == current:
                        continue
                    if req == "exit":
                        break
                    assert not executor._rpc_futures and not executor._output_futures
                    executor._pump_stop.set()
                    for t in executor._result_pump_threads:
                        t.join(4)
                        assert not t.is_alive()
                    assert not executor._rpc_futures and not executor._output_futures
                    for cond, value in zip(states, normal):
                        cond.busy_loop_s = value
                    newcls = (
                        cls
                        if req.endswith("-patch")
                        else base.MultiprocDiffusionExecutor
                    )
                    executor._result_pump = types.MethodType(
                        newcls._result_pump, executor
                    )
                    start(executor)
                    time.sleep(0.05)
                    assert all(t.is_alive() for t in executor._result_pump_threads)
                    values = [s.busy_loop_s for s in states]
                    assert values == ([0] * 4 if req.endswith("-patch") else [1] * 4)
                    print(
                        "PUMP-ARM",
                        req,
                        executor._result_pump.__func__.__code__.co_filename,
                        values,
                        flush=True,
                    )
                    current = req
                    ack.write_text(current)
            except Exception:
                traceback.print_exc()
                ack.write_text("error")

        threading.Thread(target=controller, daemon=True).start()

    cls._start_result_pump = initialize


class Finder:
    def find_spec(self, name, path=None, target=None):
        if name != "vllm_omni.diffusion.executor.multiproc_executor":
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        execute = spec.loader.exec_module

        def load(module):
            execute(module)
            attach(module)

        spec.loader.exec_module = load
        return spec


if os.environ.get("SWITCH_DIR"):
    sys.meta_path.insert(0, Finder())
