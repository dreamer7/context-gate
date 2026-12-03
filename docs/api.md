# Gate API

[Русская версия](api.ru.md)
| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/health` | — | `{"ok":true,"loaded":bool,"on_gpu":bool,"ms_load":N}` |
| POST | `/compress` | `{"text": str, "rate": float}` (rate default 0.4, lower = more aggressive) | `{"compressed": str, "ratio": float, "ms": int, "ms_wake": int?}` |
| POST | `/sleep` | — | park weights in RAM |
| POST | `/wake` | — | weights back to VRAM |

- Single worker: concurrent `/compress` → `429 {"error":"busy"}`. Client should retry.
- `ratio >= 1.0` means the corpus was not compressible at this rate; original text returned.
- Loading state: `/compress` before model is ready → `503`. Poll `/health` after start.
- Env knobs: `GATE_PORT` (8101), `GATE_IDLE_S` (120; 0 = always resident), `GATE_SD`
  (fp16 snapshot path, default `~/.cache/llmlingua-gate/sd_fp16.pt` — cwd-independent),
  `GATE_MODEL` (HF id).
