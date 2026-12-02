#!/usr/bin/env python3
"""extract_battle.py — A/B экстракторов эпизодов на РЕАЛЬНОМ окне переписки.

Протокол (скилл vision-box-setup, «Баттл-матрица»):
- окно = реальный кусок state.db за 2 часа, в котором есть >=8 идентификаторов;
- иглы заморожены ДО прогонов: список извлекается из тела скриптом и печатается;
- каждый прогон: system-промпт тот же, что в auto_episode_job; метрики —
  recall точных подстрок (пути/IP/числа/термины), шум (regex болтовни), latency;
- дайдджест каждого прогона сразу в файл /root/mem_system/battle/digest_<model>.txt.
Модели: cloud Alice flash; box gemma-4-E4B; box Ornith-1.5-9B (=vision prod).
"""
import json
import os
import re
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path

MEM0_JSON = os.environ.get("MEM0_JSON", os.path.expanduser("~/.hermes/mem0.json"))
STATE_DB = os.environ.get("STATE_DB", os.path.expanduser("~/.hermes/state.db"))
OUT = Path(os.environ.get("BATTLE_OUT", "battle"))
OUT.mkdir(exist_ok=True)

BOX = os.environ.get("BOX_URL", "http://127.0.0.1:8080/v1/chat/completions")
GEMMA = os.environ.get("GEMMA_MODEL", "gemma-4-E4B-it-Q4_K_M")
ORNITH = os.environ.get("ORNITH_MODEL", "Ornith-1.5-9B-Q4_K_M")
MAX_CHARS = 9000

SYSTEM = (
    "Ты пишешь эпизоды оперативной памяти ИИ-ассистента. "
    "Из транскрипта переписки выдели от 0 до 3 эпизодов: "
    "что конкретно делали, решали, чинили, устанавливали — со всеми "
    "именами, путями, цифрами и версиями из текста. "
    "Формат: каждый эпизод — одна строка plain text на русском, "
    "без маркеров, нумерации и пояснений. "
    "Не пиши эпизоды про саму переписку ('обсудили', 'рассказал') — "
    "только про действия и решения. "
    "Если ничего значимого не было — выведи ровно NONE."
)
NOISE_RE = re.compile(
    r"проинформир|спросил|уточн|напомн|попросил|сообщил, что|интересовался|"
    r"отправил (изображение|картинку|фото)|хочет проверить|ожидает", re.I)
IDENT_RE = re.compile(
    r"\b[\w./\-]*\.(?:gguf|py|sh|service|conf|yaml|json)\b|"
    r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d+)?\b|"
    r"\b[A-Z][A-Z0-9_]{5,}=\S+|\b\d+[KMG]B\b|\b[а-яёА-ЯЁ][\w-]{6,}\b|"
    r"/v1/[a-z/]+|:\d{4}\b")
SKIP_PREFIXES = ("[Cron delivery", "[OUT-OF-BAND", "[Context from the interrupted",
                 "[The user sent an image", "[SYSTEM", "<system", "Gateway message origin")


def pick_window():
    """последнее 2-часовое окно за сутки с максимумом идентификаторов"""
    con = sqlite3.connect(f"file:{STATE_DB}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT timestamp, role, content FROM messages WHERE role IN ('user','assistant') "
        "AND timestamp > strftime('%s','now')-86400*1.2 AND length(content)>40 "
        "ORDER BY timestamp ASC").fetchall()
    best, best_n = None, 0
    for i, (ts, _, _) in enumerate(rows):
        body, ln = [], 0
        j = i
        while j < len(rows) and rows[j][0] < ts + 7200 and ln < MAX_CHARS:
            c = rows[j][2].strip()
            if not c.startswith(SKIP_PREFIXES) and not (rows[j][1] == "assistant" and len(c) < 40):
                body.append(f"{rows[j][1]}: {c[:400]}")
                ln += len(body[-1])
            j += 1
        txt = "\n".join(body)
        n = len(set(m.group(0) for m in IDENT_RE.finditer(txt)))
        if n > best_n:
            best_n, best = n, (ts, txt)
    ts, txt = best
    needles = sorted(set(m.group(0) for m in IDENT_RE.finditer(txt)))
    return ts, txt, needles


def call(url, model, body, key, timeout):
    payload = {"model": model, "temperature": 0.2, "max_tokens": 1200,
               "messages": [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": body}]}
    if "8080" in url:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {key}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    return d["choices"][0]["message"]["content"].strip(), time.time() - t0, d.get("usage", {})


def main():
    cfg = json.load(open(MEM0_JSON))["oss"]["llm"]["config"]
    ts, body, needles = pick_window()
    print(f"окно с {time.strftime('%F %H:%M', time.localtime(ts))}, body={len(body)} симв, "
          f"игл заморожено: {len(needles)}")
    (OUT / "needles.txt").write_text("\n".join(needles))
    (OUT / "body.txt").write_text(body)
    print("ИГЛЫ:", ", ".join(needles[:15]), "...")

    runs = [("alice", cfg["openai_base_url"] + "/chat/completions", cfg["model"], cfg["api_key"], 120),
            ("gemma", BOX, GEMMA, "", 400),
            ("ornith", BOX, ORNITH, "", 400)]
    for name, url, model, key, tmo in runs:
        # warm: первый вызов прогревает свап, мёрим второй
        try:
            call(url, model, body[:2000], key, tmo)
            ans, dt, usage = call(url, model, body, key, tmo)
        except Exception as e:
            print(f"{name}: ERROR {e}")
            continue
        hits = [n for n in needles if n in ans]
        lines = [l for l in ans.splitlines() if l.strip() and l.strip().upper() != "NONE"]
        noise = sum(1 for l in lines if NOISE_RE.search(l))
        (OUT / f"digest_{name}.txt").write_text(ans)
        print(f"\n{name}: recall {len(hits)}/{len(needles)}, строк {len(lines)}, шум {noise}, "
              f"{dt:.1f} с, in={usage.get('prompt_tokens')} out={usage.get('completion_tokens')}")
        for n in needles:
            if n not in ans:
                print(f"   MISS: {n}")
    print(f"\nдайджесты в {OUT}/digest_*.txt")


if __name__ == "__main__":
    main()