import threading
import time
import statistics as st
import json
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from tests.diffusion.test_result_pump import _make_executor


def run():
    w = MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=131072, max_chunks=8)
    e = _make_executor()
    r = e._init_result_queue(w.export_handle())
    ready = threading.Thread(target=r.wait_until_ready)
    ready.start()
    w.wait_until_ready()
    ready.join(timeout=4)
    assert not ready.is_alive()
    e._result_mq = r
    e._result_mqs = [r]
    e._start_result_pump()
    pump = e._result_pump_threads[0]

    def level():
        return time.clock_gettime_ns(time.pthread_getcpuclockid(pump.ident)) / 1e6

    try:
        time.sleep(1.15)
        cpus = []
        for i in range(3):
            w.enqueue(-1, timeout=2)
            assert e._sync_result_buffer.get(timeout=3) == -1
            started = level()
            time.sleep(1.08)
            cpus.append(round(level() - started, 3))
        print("cpums", cpus, "spin", r._spin_condition.busy_loop_s, flush=True)
        for gap, n in [
            (0, 250),
            (0.0002, 60),
            (0.002, 60),
            (0.03, 25),
            (0.004, 60),
            (0.005, 60),
            (0.006, 60),
        ]:
            waits = []
            for i in range(n):
                stamps = []
                for j in [0, 1]:
                    if gap and j:
                        time.sleep(gap)
                    stamps.append(time.perf_counter())
                    w.enqueue((i, j), timeout=3)
                for j in [0, 1]:
                    assert e._sync_result_buffer.get(timeout=3) == (i, j)
                    waits.append((time.perf_counter() - stamps[j]) * 1000)
            print(
                json.dumps(
                    dict(
                        gap=gap,
                        n=len(waits),
                        p50=round(st.median(waits), 3),
                        worst=round(max(waits), 3),
                        over100=sum(x > 100 for x in waits),
                    )
                ),
                flush=True,
            )
    finally:
        e._pump_stop.set()
        pump.join(timeout=3)
        assert not pump.is_alive()
        r.shutdown()
        w.shutdown()
    print("DONE", flush=True)


if __name__ == "__main__":
    run()
