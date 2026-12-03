// Pi (pi-coding-agent) compaction client for the context-gate.
// Drop into ~/.pi/agent/extensions/ (global) or .pi/extensions/ (project).
// Replaces pi's LLM summarization at compaction with the extractive gate:
// verbatim anchors survive, zero LLM tokens, ~5 s per 150K chars.
// Falls back to pi's native LLM summary if the gate is down or returns junk.
//
// Env: GATE_URL (default http://10.217.217.61:8101), GATE_RATE (default 0.3).
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const GATE = process.env.GATE_URL ?? "http://10.217.217.61:8101";
const RATE = parseFloat(process.env.GATE_RATE ?? "0.3");
const ANCHOR_CAP = 40;
const ANCHOR_TAIL = 120_000; // scan the freshest tail only; anchors protect all occurrences

// Same extractor as the Hermes chunked_compressor plugin (03.12), plus
// coding-agent extensions. Patterns are linear-time (no catastrophic backtracking).
const PATTERNS: RegExp[] = [
  /https?:\/\/\S+/g,
  /(?:\/[\w.-]+){2,}|\b[\w.-]+(?:\/[\w.-]+)+/g,
  /\b[\w.-]+\.(?:py|sh|conf|service|pt|gguf|json|db|log|md|txt|xz|yaml|yml|img|ts|tsx|js|jsx|mjs|html|css|toml|ini|go|rs|cpp|hpp|c|h)\b/g,
  /\b[0-9a-f]{7,40}\b/g,
  /\b\d{1,3}(?:\.\d{1,3}){3}(?![\d.])/g,
  /\b[A-Z][A-Z0-9_]{3,}=[\w./:@-]+/g,
];

function countOcc(hay: string, needle: string): number {
  let n = 0, i = 0;
  while ((i = hay.indexOf(needle, i)) !== -1) { n++; i += needle.length; }
  return n;
}

function extractAnchors(body: string): string[] {
  const tail = body.length > ANCHOR_TAIL ? body.slice(-ANCHOR_TAIL) : body;
  const cnt = new Map<string, number>();
  const lastpos = new Map<string, number>();
  const patIdx = new Map<string, number>();
  for (let pi = 0; pi < PATTERNS.length; pi++) {
    const re = PATTERNS[pi];
    re.lastIndex = 0;
    let m: RegExpExecArray | null;
    while ((m = re.exec(tail)) !== null) {
      let t = m[0].replace(/[,.;:!?)'"`\]|\\=&]+$/, "");
      if (t.length < 8 || t.length > 100) continue; // gate rejects force_tokens > 100
      const e = m.index + m[0].length;
      const nxt = tail.slice(e, e + 2);
      if (nxt[0] === "." && /[A-Za-z0-9]/.test(nxt[1] ?? "")) continue; // ends mid-word with dot
      if (nxt[0] && /[A-Za-z0-9_\/+-]/.test(nxt[0])) continue;          // match continues
      const prv = tail[m.index - 1] ?? "";
      if (t[0] !== "/" && prv && /[A-Za-z0-9_\-./]/.test(prv)) continue; // glued to a word
      cnt.set(t, (cnt.get(t) ?? 0) + 1);
      patIdx.set(t, Math.min(patIdx.get(t) ?? 99, pi));
      lastpos.set(t, Math.max(lastpos.get(t) ?? 0, e));
    }
  }
  // rarity filter: hex/IP/KEY=VAL keep <=8; paths and filenames <=20 — in coding
  // sessions the most-edited file (highest count) is exactly the important one.
  const rareCap = (t: string, pi?: number) => (pi !== undefined && (pi === 1 || pi === 2)) ? 20 : 8;
  const cands = [...cnt.keys()].filter((t) => (cnt.get(t) ?? 0) <= rareCap(t, patIdx.get(t)));
  cands.sort((a, b) => {
    const r = Math.floor((lastpos.get(b) ?? 0) / 20_000) - Math.floor((lastpos.get(a) ?? 0) / 20_000);
    if (r !== 0) return r;
    const c = (cnt.get(a) ?? 0) - (cnt.get(b) ?? 0);
    if (c !== 0) return c;
    return b.length - a.length;
  });
  const kept: string[] = [];
  const countIn = (hays: string[], sub: string) => hays.reduce((s, h) => s + countOcc(h, sub), 0);
  for (const t of cands.slice(0, 60)) {
    // t supersedes shorter substrings — unless the short one has occurrences
    // outside the longer anchors (hot bare filename alongside its full path)
    for (let i = kept.length - 1; i >= 0; i--) {
      const k = kept[i];
      if (t.includes(k) && !(k.length <= 40 && (cnt.get(k) ?? 0) > countOcc(t, k) + countIn(kept.filter((x) => x !== k && x.includes(k)), k))) {
        kept.splice(i, 1);
      }
    }
    const inside = kept.filter((k) => k.includes(t));
    if (inside.length) {
      // long anchors: skip if fully inside a longer kept one. short anchors
      // (bare filenames, KEY=VAL) get their own slot when they also occur outside.
      if (t.length > 40 || (cnt.get(t) ?? 0) <= inside.reduce((s, k) => s + countOcc(k, t), 0)) continue;
    }
    kept.push(t);
    if (kept.length >= ANCHOR_CAP) break;
  }
  return kept;
}

// Shadow telemetry only: rate stays RATE; density+would_rate logged for calibration
function codeDensity(body: string): number {
  const CALL_RE = /[A-Za-z_][A-Za-z0-9_]{1,}\(/g;
  const dens = (text: string): number => {
    const n = text.length || 1;
    let specials = 0;
    for (const ch of text) if ("{}[]()/\\|=<>:;*`".includes(ch)) specials++;
    let indent = 0;
    for (const ln of text.split("\n")) if (ln.startsWith("  ") || ln.startsWith("\t ") || ln.startsWith("\t")) indent += ln.length;
    CALL_RE.lastIndex = 0;
    const calls = (text.match(CALL_RE)?.length ?? 0) * 10;
    return Math.min(1, (specials + indent + calls) / n);
  };
  const tail = body.length > 40_000 ? body.slice(-40_000) : body;
  return 0.5 * dens(body) + 0.5 * dens(tail);
}
const shadowRate = (cd: number) => Math.min(0.38, Math.max(0.25, 0.25 + cd * 0.3));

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
    const cd = codeDensity(text);
    try {
      const res = await fetch(`${GATE}/compress`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ text, rate: RATE, force_tokens: extractAnchors(text) }),
      });
      if (!res.ok) return undefined; // gate busy/down -> pi native summarizer
      const d = await res.json();
      if (typeof d.compressed !== "string" || !d.compressed.trim()) return undefined;
      return {
        compaction: {
          summary: d.compressed,
          firstKeptEntryId: p.firstKeptEntryId,
          tokensBefore: p.tokensBefore,
          details: { source: "context-gate", ratio: d.ratio, ms: d.ms, anchors: d.force_tokens_used ?? null, rate: RATE, code_density: +cd.toFixed(3), would_rate: +shadowRate(cd).toFixed(3), gate: GATE },
        },
      };
    } catch {
      return undefined; // connection error -> pi native summarizer
    }
  });
}
