#!/usr/bin/env python3
"""Resident LLMLingua-2 extractive-compression gate on the vision-box 6700.

HTTP API (stdlib ThreadingHTTPServer — one thread per request; /compress serialized via
lock; socket read timeout 30s so a half-dead client cannot pin a thread forever):
  GET  /health      -> {"ok":true,"loaded":bool,"on_gpu":bool,"ms_load":N}
  POST /compress    -> body JSON {"text": "...", "rate": 0.4}
                    -> {"compressed": "...", "ratio": x, "ms": N, "ms_wake": N?}
  POST /sleep       -> park weights in RAM (manual)
  POST /wake        -> back to VRAM (manual)
Model: microsoft/llmlingua-2-xlm-roberta-large-meetingbank, fp16 on HIP (gfx1031 via
HSA_OVERRIDE_GFX_VERSION=10.3.0). Loaded ONCE at startup (~5 min: hipBLASLt JIT compiles
per process; the 20s forward is worth it). systemd unit: llmlingua-gate.service.

Idle-suspend (Path 1, 02.12): after GATE_IDLE_S seconds without /compress, weights
move to system RAM (VRAM freed for SD/FLUX/llama-swap overlap); the next /compress
transparently moves them back (~1-2 s H2D) — hipBLASLt/MIOpen JIT kernels compiled in
THIS process survive the round-trip, so there is no re-warm penalty. GATE_IDLE_S=0
disables (always-resident mode).
"""
import json, os, time, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BATCH = int(os.environ.get("GATE_BATCH", "24"))
MODEL = os.environ.get("GATE_MODEL", "microsoft/llmlingua-2-xlm-roberta-large-meetingbank")
PORT = int(os.environ.get("GATE_PORT", "8101"))
IDLE_S = float(os.environ.get("GATE_IDLE_S", "120"))
_state = {"pc": None, "ms_load": 0, "lock": threading.Lock(),
          "on_gpu": False, "last_activity": 0.0}


def _load():
    t0 = time.time()
    import torch
    _stamp = lambda m: print(f"gate: load+{time.time()-t0:.1f}s {m}", flush=True)
    from llmlingua import PromptCompressor
    sd_path = os.environ.get(
        "GATE_SD",
        os.path.expanduser("~/.cache/llmlingua-gate/sd_fp16.pt"))
    # Default lives in the running user's cache dir (cwd-independent; a relative path
    # would resolve against systemd's WorkingDirectory=/ and silently fall back to the
    # slow fp32-from-hub path ~300s). GATE_SD env var overrides.
    if os.path.exists(sd_path):
        # Fast boot (~20s): fp16 state_dict from disk. fp32 on GPU is ~300s on this
        # stack (pathological torch H2D under HSA override) — never take that path.
        from transformers import AutoConfig, AutoModelForTokenClassification
        cfg = AutoConfig.from_pretrained(MODEL)
        _stamp("config")
        model = AutoModelForTokenClassification.from_config(cfg).half()
        _stamp("from_config fp16")
        model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True), strict=False)
        _stamp("sd_fp16 from disk")
        model = model.to("cuda:0").eval()
        _stamp("model->cuda")
        pc = PromptCompressor(model_name=MODEL, device_map="cpu", use_llmlingua2=True,
                              llmlingua2_config={"max_batch_size": BATCH})
        _stamp("PromptCompressor ctor")
        pc.model = model
        pc.device = "cuda:0"
        # PromptCompressor.__init__ still downloaded/loaded the fp32 original on CPU
        # (~2.2 GB RAM) which we just replaced with our fp16 model — reclaim now.
        import gc; gc.collect()
        _stamp("gc done")
    else:
        pc = PromptCompressor(model_name=MODEL, device_map="cuda:0", use_llmlingua2=True,
                              llmlingua2_config={"max_batch_size": BATCH})
        pc.model = pc.model.half()
        try:
            os.makedirs(os.path.dirname(sd_path), exist_ok=True)
            torch.save({k: v.half() for k, v in pc.model.state_dict().items()}, sd_path)
            print("gate: saved sd_fp16 for next fast boot", flush=True)
        except Exception as e:
            print(f"gate: sd save failed: {e}", flush=True)
    _state["pc"] = pc
    _state["on_gpu"] = True
    _state["last_activity"] = time.time()
    _state["ms_load"] = int((time.time() - t0) * 1000)
    print(f"gate loaded in {_state['ms_load']}ms (idle_s={IDLE_S})", flush=True)


def _idle_watchdog():
    while True:
        time.sleep(5)
        if IDLE_S <= 0 or _state["pc"] is None or not _state["on_gpu"]:
            continue
        if time.time() - _state["last_activity"] < IDLE_S:
            continue
        if not _state["lock"].acquire(blocking=False):
            continue  # a compression is running; try again next tick
        try:
            t0 = time.time()
            import torch
            _state["pc"].model = _state["pc"].model.to("cpu")
            torch.cuda.empty_cache()
            _state["on_gpu"] = False
            print(f"gate: idle-suspend to RAM ({int((time.time()-t0)*1000)}ms, VRAM freed)", flush=True)
        except Exception as e:
            print(f"gate: idle-suspend failed: {type(e).__name__}: {e}", flush=True)
        finally:
            _state["lock"].release()


class H(BaseHTTPRequestHandler):
    # socketserver StreamRequestHandler applies this to the connection: a client that
    # sends Content-Length then dies mid-body must not hang the handler thread forever
    timeout = 30

    def log_message(self, fmt, *args):
        print(time.strftime("%H:%M:%S"), self.command, self.path, flush=True)

    def _send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send(200, {"ok": _state["pc"] is not None, "ms_load": _state["ms_load"],
                             "on_gpu": _state["on_gpu"]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.startswith("/sleep"):
            # park model weights in system RAM, free VRAM for flux/other exclusive users
            if _state["pc"] is None:
                return self._send(503, {"error": "model not loaded yet"})
            t0 = time.time()
            with _state["lock"]:
                import torch
                _state["pc"].model = _state["pc"].model.to("cpu")
                torch.cuda.empty_cache()
                _state["on_gpu"] = False
            return self._send(200, {"slept": True, "ms": int((time.time() - t0) * 1000)})
        if self.path.startswith("/wake"):
            if _state["pc"] is None:
                return self._send(503, {"error": "model not loaded yet"})
            t0 = time.time()
            with _state["lock"]:
                _state["pc"].model = _state["pc"].model.to("cuda:0")
                _state["on_gpu"] = True
                _state["last_activity"] = time.time()
            return self._send(200, {"awake": True, "ms": int((time.time() - t0) * 1000)})
        if not self.path.startswith("/compress"):
            return self._send(404, {"error": "not found"})
        if _state["pc"] is None:
            return self._send(503, {"error": "model not loaded yet"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode())
            text = req["text"]
            rate = float(req.get("rate", 0.4))
            ft = req.get("force_tokens") or []
            if not isinstance(ft, list) or any(not isinstance(x, str) for x in ft):
                return self._send(400, {"error": "force_tokens must be a list of strings"})
            if len(ft) > 100:  # llmlingua max_force_token
                return self._send(400, {"error": "force_tokens > 100"})
            drop_consec = bool(req.get("drop_consecutive", False))
        except Exception as e:
            return self._send(400, {"error": f"bad request: {e}"})
        if not (0.05 <= rate <= 0.95):
            return self._send(400, {"error": f"rate out of range: {rate}"})
        if len(text) < 500:
            # not worth waking the model for this — client should keep the original
            return self._send(200, {"compressed": None, "ratio": 1.0, "ms": 0,
                                    "note": "too short, use original"})
        t0 = time.time()
        if not _state["lock"].acquire(blocking=False):
            return self._send(429, {"error": "gate busy"})
        try:
            _state["last_activity"] = time.time()
            ms_wake = 0
            if not _state["on_gpu"]:
                tw = time.time()
                _state["pc"].model = _state["pc"].model.to("cuda:0")
                _state["on_gpu"] = True
                ms_wake = int((time.time() - tw) * 1000)
                print(f"gate: auto-wake to VRAM in {ms_wake}ms", flush=True)
            res = _state["pc"].compress_prompt([text], rate=rate, target_token=-1,
                                               force_tokens=ft, drop_consecutive=drop_consec)
            out = res["compressed_prompt"]
            _state["last_activity"] = time.time()
            if len(out) >= len(text):
                return self._send(200, {"compressed": None, "ratio": 1.0,
                                        "ms": int((time.time() - t0) * 1000),
                                        "ms_wake": ms_wake,
                                        "note": "input not compressible, use original"})
            return self._send(200, {"compressed": out, "ratio": round(len(text) / max(len(out), 1), 2),
                                    "ms": int((time.time() - t0) * 1000), "ms_wake": ms_wake})
        except Exception as e:
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        finally:
            _state["lock"].release()


def main():
    threading.Thread(target=_load, daemon=True).start()
    threading.Thread(target=_idle_watchdog, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), H)
    print(f"gate listening on :{PORT}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
