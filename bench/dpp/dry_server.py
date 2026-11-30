"""DRY=1 stand-in for serve_paged (the $0 dry box only): /health and a streaming /v1/completions, with a per-arm step time,
and a counters file in the hook's format, so the runner, the pass driver and the reducer run unchanged. Stdlib only."""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ARM = os.environ["DRY_ARM"]
STEP = {"A0": 0.004, "A1": 0.019, "A2": 0.006, "A3": 0.009}[ARM]       # a scaled-down shape of the predicted arms
OUT = os.environ["DPP_COUNTERS_OUT"]
C = {f"{p}_{k}": 0 for p in ("decode", "prefill") for k in ("calls", "routed", "nonvram", "dram_cpu_rows",
                                                            "dram_gpu_rows", "dram_gpu_unique")}
C["force_gpu_decode"] = int(os.environ.get("DPP_FORCE_GPU_DECODE", "0") == "1")
C["mode_calls_false"] = 0


def tick():
    while True:
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(C, t=time.time())) + "\n")
        time.sleep(0.2)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"status": "ready", "dry": True, "arm": ARM}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        n = int(req.get("max_tokens", 16))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(n):
            time.sleep(STEP)
            if i:
                C["decode_calls"] += 48
                C["decode_routed"] += 384
                off = 0 if ARM == "A0" else 77
                C["decode_nonvram"] += off
                C["decode_dram_cpu_rows" if ARM == "A1" else "decode_dram_gpu_rows"] += off
                C["mode_calls_false"] += 48 if C["force_gpu_decode"] else 0
            msg = {"choices": [{"text": f"t{i} ", "index": 0}]}
            self.wfile.write(f"data: {json.dumps(msg)}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': n}})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


threading.Thread(target=tick, daemon=True).start()
ThreadingHTTPServer(("127.0.0.1", int(os.environ["E4B_PORT"])), H).serve_forever()
