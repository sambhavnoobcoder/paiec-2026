"""Local stand-in for the Anthropic Messages API, for tests only. Binds 127.0.0.1; never reachable from outside.

  python mock_anthropic.py <port> <mode> [answers_dir ...]
mode:
  replay   answer each requested item from the saved Opus answers (x_opus4/x_opus5 in/ + out/), matched on the
           system fields + item view; an unknown item gets p 0.5. Deterministic.
  claude   answer through headless Claude Code (Opus) as user sambhav: dev quality checks only, small volumes.
  429 | 500 | 401 | slow | refusal | garbage | flaky   failure modes for the fallback tests (flaky: every 2nd call 500).
Every request is appended to requests.jsonl next to this file (item count, headers present, effort), never the key.
"""
import glob
import http.server
import json
import os
import subprocess
import sys
import threading
import random
import time

PORT, MODE = int(sys.argv[1]), sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "requests.jsonl")
IDX = {}


def vkey(system, v):
    return json.dumps([system, v.get("features", ""), v.get("text", "")], sort_keys=True, ensure_ascii=False)


for d in (sys.argv[3:] or ["/root/paiec/x_opus4", "/root/paiec/x_opus5"]):
    inp = {}
    for f in glob.glob(f"{d}/in/*.json"):
        for e in json.load(open(f)):
            inp[e["pair"]] = e
    for f in glob.glob(f"{d}/out/*.json"):
        for e in json.load(open(f)):
            src = inp.get(e["pair"])
            if not src:
                continue
            views = {it["n"]: it for it in src["items"]}
            for it in e["items"]:
                if it["n"] in views:
                    IDX[vkey(src["system"], views[it["n"]])] = float(it["p_correct"])
N = {"calls": 0}
# hosted emulation: sleep a real judge latency (x_api/fmt batch calls) times MOCK_LAT_SCALE before each replay answer
LAT = json.load(open(os.environ["MOCK_LAT_FILE"])) if os.environ.get("MOCK_LAT_FILE") else []
LSCALE = float(os.environ.get("MOCK_LAT_SCALE") or 1.0)
LK = threading.Lock()


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj, headers=()):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.send(200, {"data": [{"id": "claude-opus-5-5"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", "0"))))
        entry = json.loads(body["messages"][0]["content"])
        with LK:
            N["calls"] += 1
            nc = N["calls"]
            with open(LOG, "a") as f:
                f.write(json.dumps({"t": time.time(), "n": len(entry["items"]), "mode": MODE,
                                    "has_key": bool(self.headers.get("x-api-key")),
                                    "version": self.headers.get("anthropic-version"),
                                    "beta": self.headers.get("anthropic-beta"), "effort": body.get("output_config", {}).get("effort"),
                                    "fallbacks": body.get("fallbacks"), "schema": "format" in body.get("output_config", {})}) + "\n")
        if self.path != "/v1/messages":
            return self.send(404, {"type": "error"})
        mode = MODE
        if mode == "flaky":
            mode = "500" if nc % 2 == 0 else "replay"
        if mode == "429":
            return self.send(429, {"type": "error", "error": {"type": "rate_limit_error"}}, [("retry-after", "3")])
        if mode == "500":
            return self.send(500, {"type": "error", "error": {"type": "api_error"}})
        if mode == "401":
            return self.send(401, {"type": "error", "error": {"type": "authentication_error"}})
        if mode == "slow":
            time.sleep(60)
        if mode == "refusal":
            return self.send(200, {"content": [], "stop_reason": "refusal", "usage": {"input_tokens": 10, "output_tokens": 0}})
        if mode == "garbage":
            return self.send(200, {"content": [{"type": "text", "text": "I cannot rate these."}], "stop_reason": "end_turn",
                                   "usage": {"input_tokens": 10, "output_tokens": 5}})
        if mode == "claude":
            r = subprocess.run(["sudo", "-n", "-u", "sambhav", "claude", "-p", "--model", "opus", "--effort",
                                body.get("output_config", {}).get("effort", "medium"), "--tools", "", "--setting-sources", "",
                                "--output-format", "json", "--system-prompt", body["system"]],
                               input=body["messages"][0]["content"], capture_output=True, text=True, timeout=600, cwd="/tmp")
            j = json.loads(r.stdout)
            u = j.get("usage") or {}
            return self.send(200, {"content": [{"type": "text", "text": j.get("result", "")}], "stop_reason": "end_turn",
                                   "usage": {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0)}})
        items = [{"n": it["n"], "p_correct": IDX.get(vkey(entry["system"], it), 0.5), "difficulty": 3} for it in entry["items"]]
        miss = sum(vkey(entry["system"], it) not in IDX for it in entry["items"])
        if miss:
            with LK, open(LOG, "a") as f:
                f.write(json.dumps({"t": time.time(), "unknown_items": miss}) + "\n")
        if LAT:
            time.sleep(random.choice(LAT) * LSCALE)
        out = {"rate": sum(i["p_correct"] for i in items) / len(items), "items": items}
        self.send(200, {"content": [{"type": "text", "text": json.dumps(out)}], "stop_reason": "end_turn",
                        "usage": {"input_tokens": 250 * len(items), "output_tokens": 40 * len(items)}})


print(f"mock {MODE} on 127.0.0.1:{PORT}, {len(IDX)} saved answers", flush=True)
http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
