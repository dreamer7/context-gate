// Pi (pi-coding-agent) compaction client for the context-gate.
// Drop into ~/.pi/agent/extensions/ (global) or .pi/extensions/ (project).
// Replaces pi's LLM summarization at compaction with the extractive gate:
// verbatim anchors survive, zero LLM tokens, ~5 s per 150K chars.
// Falls back to pi's native LLM summary if the gate is down or returns junk.
//
// Env: GATE_URL (default http://127.0.0.1:8101), GATE_RATE (default 0.4).
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const GATE = process.env.GATE_URL ?? "http://127.0.0.1:8101";
const RATE = parseFloat(process.env.GATE_RATE ?? "0.4");

function render(msg: any): string {
  const role = msg?.role ?? msg?.type ?? "msg";
  let text = "";
  if (typeof msg?.content === "string") text = msg.content;
  else if (Array.isArray(msg?.content))
    text = msg.content
      .filter((p: any) => p?.type === "text")
      .map((p: any) => p.text ?? "")
      .join("\n");
  return `[${role}] ${text}`.trim();
}

export default function (pi: ExtensionAPI) {
  pi.on("session_before_compact", async (event) => {
    const p = event.preparation;
    const parts: string[] = [];
    if (p.previousSummary) parts.push("PREVIOUS SUMMARY:\n" + p.previousSummary);
    for (const m of p.messagesToSummarize) parts.push(render(m));
    for (const m of p.turnPrefixMessages) parts.push(render(m));
    const text = parts.filter(Boolean).join("\n\n");
    if (!text.trim()) return undefined;
    try {
      const res = await fetch(`${GATE}/compress`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ text, rate: RATE }),
      });
      if (!res.ok) return undefined; // gate busy/down -> pi native summarizer
      const d = await res.json();
      if (typeof d.compressed !== "string" || !d.compressed.trim()) return undefined;
      return {
        compaction: {
          summary: d.compressed,
          firstKeptEntryId: p.firstKeptEntryId,
          tokensBefore: p.tokensBefore,
          details: { source: "context-gate", ratio: d.ratio, ms: d.ms, gate: GATE },
        },
      };
    } catch {
      return undefined; // connection error -> pi native summarizer
    }
  });
}
