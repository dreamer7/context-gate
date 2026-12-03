# context-gate

**English** · [Русская версия](README.ru.md)

**Extractive context compression for AI agents.** A resident HTTP gate around
LLMLingua-2 that compresses 150K-character agent transcripts ×2.3 in ~5 seconds
on a 10 GB AMD GPU — verbatim anchors preserved, zero cloud calls, zero LLM tokens.

Built as the context-compaction path for [Hermes Agent](https://github.com/NousResearch/hermes-agent)
sessions, but the gate itself is a plain HTTP service — any agent framework can use it.

```
POST /compress  {"text": "<154,065 chars of real agent session>", "rate": 0.4}
→  {"compressed": "<65,832 chars>", "ratio": 0.43, "ms": 5264}
```

14 of 15 mechanically-extracted anchors (IDs, IPs, env vars, file paths, URLs,
commit hashes) survive byte-for-byte; the digest is token-efficient because it
keeps *the original text* minus low-information tokens — unlike LLM
summarization, it cannot hallucinate identifiers away.

> Update 03.12: plugin client now extracts up to 40 dynamic anchors per
> request (`force_tokens`) and the default rate is 0.3 — measured 11/14 adversarial
> needles on a 207K-char corpus at ratio x3.3, scan cost 29 ms.

## Why extractive beats LLM-summarizer compaction

| | context-gate (LLMLingua-2) | LLM summarizer (local 4–9B) | LLM summarizer (cloud flash) |
|---|---|---|---|
| 150K-char corpus latency | **5.3 s** | 40–90 s + model swap | 20–60 s + network |
| Verbatim anchors (15 frozen needles) | **14/15** | ≤4/5, format ignored | high recall, but paraphrases |
| Hallucination risk | none (subword pruning only) | rewrites facts, drops paths | rewrites facts |
| Cost per compaction | ~0 (local GPU) | 60–150K output tokens | ~₽0.1/1K tokens, recurring |
| Noise in downstream memory store | 0%* | — | 16% junk records observed in production* |

\* observed in our production mem0 pipeline with a cloud flash extractor, not from the compression test itself.

We battle-tested this matrix (see `bench/`): every local generative model we
tried — 1.7B to 9B, Q4 to BF16 — failed either anchor recall or output format
or took 10× the time of the gate. The extractive path won every round and
became our production default, with cloud LLM compaction kept only as fallback.

## Benchmarks (measured on RX 6700 10 GB, ROCm 6.4.1)

| Metric | Value |
|---|---|
| Compression ratio (agent transcripts, Russian+English mix) | ×2.29–2.35 |
| Throughput | ~30K chars/s |
| Cold process boot (fp16 state-dict trick, see below) | **22 s** (naive boot: 300+ s) |
| Idle → weights parked in system RAM | 510 ms, frees ~1.3 GB VRAM |
| Wake on next request (`model.to(cuda)`, JIT kernels preserved) | **196 ms** |
| VRAM budget of the gate | ~1.3 GB (coexists with SDXL/FLUX on the same card) |

An 80K-token summarizer prompt compressed through the gate cut a compaction
cycle from minutes (chunked cloud calls) to 5.9 s end-to-end, reclaiming 66%
of the session window in place.

## Quickstart

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r gate/requirements-pinned.txt   # exact pins matter, see below
python gate/make_sd_fp16.py                   # downloads model, saves fp16 state dict
sudo cp gate/llmlingua-gate.service /etc/systemd/system/
sudo systemctl enable --now llmlingua-gate
curl -s localhost:8101/health                 # {"ok": true, "on_gpu": true}
```

Tested on AMD RDNA2 (gfx1031 via `HSA_OVERRIDE_GFX_VERSION=10.3.0`, ROCm 6.4.1).
The server is stdlib-only HTTP + torch; on NVIDIA it should work unchanged
(`device_map`/`.half()` path), not yet verified — PRs with NVIDIA measurements welcome.
CPU mode works but is ~50× slower (150K chars ≈ 13 min, extrapolated from a measured 45K chars in 806 s).

## The gate (`gate/gate_server.py`)

- single worker, serialized compression, `429 busy` if already running;
- `/compress` takes the **whole corpus in one POST** — LLMLingua-2 chunks it
  internally into 512-token windows, batch 24. Do *not* pre-split by lines:
  per-line scoring destroys cross-sentence context and recall collapses;
- `GATE_IDLE_S` watchdog parks weights in system RAM after N idle seconds
  (0 = always resident); the next `/compress` wakes them transparently.
  Because the park/wake happens **inside the live process**, hipBLASLt/MIOpen
  JIT kernels are NOT rebuilt — wake is H2D transfer only (~0.2 s).
  `systemctl stop/start` instead would pay 24–60 s of JIT recompilation —
  that is the whole reason the gate is a resident daemon;
- `/sleep`, `/wake` manual controls; `/health` reports `on_gpu`.

### Fast boot trick

`PromptCompressor(device_map="cuda:0")` on ROCm with `HSA_OVERRIDE` takes a
pathological fp32 H2D route: 300+ s. We save the model's `state_dict()` as fp16
once (`make_sd_fp16.py`) and rebuild the compressor from it: boot → 22 s,
compression ratio unchanged.

### Pinning

`llmlingua==0.2.2` needs one API patch on `transformers>=4.43`
(`past_key_values` attribute) — shipped in `gate/patches/` as a small diff with
backup logic. Other known traps are documented in `docs/pitfalls.md`
(hipBLASLt JIT is not cached across processes; tokenizer budget vs real tokens
for Russian text lies by ~3×; `llmlingua2_config` batch knobs).

## Hermes integration (`plugin/`)

`chunked_compressor` context engine: gate first (digest = final, no second LLM
pass), fallback = chunked ≤18K-token calls to an auxiliary LLM, final fallback =
built-in compressor; total ceiling 1800 s. Includes the update-guard pattern
that re-applies our plugin patches after upstream upgrades.

## Using it without Hermes (`client/`)

20-line Python example + API contract (one-shot POST, `ratio`, 429 handling,
retry on cold boot).

## Repo layout

```
gate/      server, fast-boot script, systemd unit + ROCm drop-in, pinned deps, patches
plugin/    Hermes context-engine plugin (master copy) + update guard
client/    minimal standalone client + API notes; pi-gate-compaction.ts extension for pi (pi-coding-agent)
bench/     frozen needle sets, harness, full model-battle results
docs/      API spec, pitfalls, VRAM budgets (RU twins: *.ru.md)
scripts/   deploy.sh, healthcheck.sh
```

## What this is not

- not a general text summarizer — it is compaction for your *own* agent history;
- ratio ~×2.3 is the practical ceiling at rate 0.4; pushing lower starts
  dropping anchors (we publish the recall/rate curve in `bench/`);
- the Hermes plugin tracks Hermes' internal compressor APIs (currently
  untracked-by-policy in upstream) — the gate and client are stable, the plugin
  may need adjustment after Hermes updates (the guard script is included).

## License

Code: MIT. Base model: `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` (MIT).
The 1.3 GB fp16 weight snapshot can be regenerated locally with one command and
is also attached to releases.
