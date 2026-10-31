"""One hosted-style evaluation worker: a fresh process that imports model.py and predicts the targets handed to it."""
import importlib.util
import os
import sys
import time


def main(build, labeled, q_in, q_out, env):
    os.environ.update(env)
    sys.path.insert(0, build)
    spec = importlib.util.spec_from_file_location("model", os.path.join(build, "model.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    q_out.put(("ready", os.getpid(), 0.0))
    while True:
        task = q_in.get()
        if task is None:
            return
        i, inp = task
        t = time.time()
        try:
            p = float(m.predict(inp, labeled))
        except Exception:  # noqa: BLE001
            p = None
        q_out.put((i, p, time.time() - t))
