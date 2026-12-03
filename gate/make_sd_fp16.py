#!/usr/bin/env python3
"""One-time fast-boot snapshot: download the public MIT model, save fp16 state_dict.

Why: PromptCompressor(device_map="cuda:0") on ROCm+HSA_OVERRIDE takes a pathological
fp32 H2D route (~300+ s boot). gate_server.py then loads from this snapshot in ~20 s.
The first gate_server run without a snapshot creates it automatically — this script
just does it up front, offline-friendly.
"""
import os
MODEL = os.environ.get("GATE_MODEL", "microsoft/llmlingua-2-xlm-roberta-large-meetingbank")
OUT = os.environ.get("GATE_SD", os.path.expanduser("~/.cache/llmlingua-gate/sd_fp16.pt"))
import torch
from llmlingua import PromptCompressor
pc = PromptCompressor(model_name=MODEL, device_map="cpu", use_llmlingua2=True)
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
torch.save({k: v.half() for k, v in pc.model.state_dict().items()}, OUT)
print(f"saved {OUT} ({os.path.getsize(OUT)/1e6:.0f} MB)")
