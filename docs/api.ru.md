# API гейта

[English](api.md)

| Метод | Путь | Тело | Ответ |
|---|---|---|---|
| GET | `/health` | — | `{"ok":true,"loaded":bool,"on_gpu":bool,"ms_load":N}` |
| POST | `/compress` | `{"text": str, "rate": float}` (rate по умолчанию 0.4, меньше = агрессивнее) | `{"compressed": str, "ratio": float, "ms": int, "ms_wake": int?}` |
| POST | `/sleep` | — | припарковать веса в RAM |
| POST | `/wake` | — | веса обратно в VRAM |

- Один воркер: параллельные `/compress` → `429 {"error":"busy"}`. Клиент должен ретраить.
- `ratio >= 1.0` означает, что корпус на этом rate несжимаем; возвращается исходный текст.
- Состояние загрузки: `/compress` до готовности модели → `503`. После старта поллите `/health`.
- Рычаги окружения: `GATE_PORT` (8101), `GATE_IDLE_S` (120; 0 = всегда резидентно), `GATE_SD`
  (путь к fp16-слепку, по умолчанию `~/.cache/llmlingua-gate/sd_fp16.pt` — не зависит от cwd),
  `GATE_MODEL` (HF id).
