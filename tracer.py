# tracer.py
from __future__ import annotations
import sys, json
from time import perf_counter
from datetime import datetime
from contextlib import contextmanager

class Tracer:
    def __init__(self, enabled: bool = False, stream=None):
        self.enabled = enabled
        self.stream = stream or sys.stderr
        self.events = []  # [{name, dt_s, meta, t_start, t_end}]

    def _ts(self) -> str:
        return datetime.now().strftime("%H:%M:%S.%f")[:-3]

    def log(self, msg: str):
        if not self.enabled: return
        print(f"[{self._ts()}] {msg}", file=self.stream, flush=True)

    @contextmanager
    def step(self, name: str, **meta):
        if not self.enabled:
            yield
            return
        t0 = perf_counter()
        self.log(f"▶ start: {name}")
        try:
            yield
        finally:
            dt = perf_counter() - t0
            self.log(f"✔ done : {name} ({dt:.3f}s)")
            self.events.append({
                "name": name, "dt_s": round(dt, 6),
                "meta": meta or {}, "t_end": self._ts()
            })

    def dump_json(self, path: str):
        if not self.enabled: return
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.events, f, ensure_ascii=False, indent=2)
