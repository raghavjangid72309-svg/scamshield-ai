// Render's Blueprint passes the service's short name (e.g. "scamshield-api-zgkx"), with no
// protocol or domain, so complete it to https://<name>.onrender.com.
const rawApi = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");
const withDomain = /^https?:\/\//.test(rawApi) || rawApi.includes(".") ? rawApi : `${rawApi}.onrender.com`;
export const API_URL = /^https?:\/\//.test(withDomain) ? withDomain : `https://${withDomain}`;

export type Signal = { phrase: string; weight: number };
export type ModelScore = { name: string; scam_probability: number; label: "scam" | "safe" };
export type Prediction = {
  label: "scam" | "safe";
  scam_probability: number;
  verdict: string;
  model: string;
  scores: ModelScore[];
  scam_signals: Signal[];
  safe_signals: Signal[];
  normalised_text: string;
  latency_ms: number;
};

export async function predict(text: string, signal?: AbortSignal): Promise<Prediction> {
  const res = await fetch(`${API_URL}/predict`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ text }),
    signal,
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(typeof detail?.detail === "string" ? detail.detail : `The model server returned ${res.status}.`);
  }
  return res.json();
}

/** Split text into plain and highlighted runs for the phrases the model weighted. */
export type Run = { text: string; kind?: "scam" | "safe"; weight?: number };

const escape = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const LETTER = "\\p{L}\\p{M}\\p{N}";

export function highlight(text: string, scam: Signal[], safe: Signal[]): Run[] {
  const marks: { start: number; end: number; kind: "scam" | "safe"; weight: number }[] = [];
  const all = [
    ...scam.map((s) => ({ ...s, kind: "scam" as const })),
    ...safe.map((s) => ({ ...s, kind: "safe" as const })),
  ].sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));

  for (const sig of all) {
    const words = sig.phrase.split(/\s+/).map(escape).join(`[^${LETTER}]+`);
    const re = new RegExp(`(?<![${LETTER}])${words}(?![${LETTER}])`, "giu");
    for (const m of text.matchAll(re)) {
      const start = m.index ?? 0;
      const end = start + m[0].length;
      if (!marks.some((k) => start < k.end && end > k.start)) {
        marks.push({ start, end, kind: sig.kind, weight: sig.weight });
      }
    }
  }
  marks.sort((a, b) => a.start - b.start);
  const runs: Run[] = [];
  let at = 0;
  for (const m of marks) {
    if (m.start > at) runs.push({ text: text.slice(at, m.start) });
    runs.push({ text: text.slice(m.start, m.end), kind: m.kind, weight: m.weight });
    at = m.end;
  }
  if (at < text.length) runs.push({ text: text.slice(at) });
  return runs;
}
