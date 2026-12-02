# Pitfalls (each one cost us a debugging session)

[Русская версия](pitfalls.ru.md)
1. **hipBLASLt/MIOpen JIT is per-process.** A fresh llama-server/torch process pays
   24–60 s of kernel compilation on ROCm; the second forward in the same process is 20 s→1.2 s.
   This is *why* the gate is a resident daemon, and why idle-suspend uses in-process
   `.to("cpu")/.to("cuda:0")` (kernels survive, wake = 196 ms) instead of restarting the unit.
2. **fp32 H2D on ROCm+HSA_OVERRIDE is pathological**: `device_map="cuda:0"` boot = 300+ s.
   Always restore from the fp16 state-dict snapshot (~20 s).
3. **Never pre-split the corpus by lines/paragraphs before /compress.** LLMLingua-2 scores
   tokens inside 512-token windows; per-line calls destroy cross-sentence context and
   verbatim recall collapses. One POST with the whole corpus; the library batches internally.
4. **Word-count token estimates lie ~3× for Russian.** "19K tokens" by words was actually
   ~60K real tokens. Budget by characters (2.1–2.7 chars/token for ru+en mix) or by
   `len(tokenizer(text))`.
5. **llmlingua 0.2.2 breaks on transformers>=4.43** (`past_key_values` positional call).
   Patch: `gate/patches/` (named kwargs, drop `use_cache`). Keep the `.bak`.
6. **`llmlingua2_config={"max_batch_size": 24}`** — the default batch underperforms;
   24 is the measured sweet spot on 10 GB VRAM.
7. **Idle-timer resets on *any* /compress** — when benchmarking the suspend cycle, keep the
   gate quiet; live traffic will keep it awake (which is correct behavior, but breaks the bench).
8. **`estimate_tokens_rough` style heuristics** in context engines must match what the serving
   stack actually charges, or chunk budgets overshoot and the fallback 400s.
