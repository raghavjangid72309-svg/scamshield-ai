// Copies evaluation results from ../ml/reports into data/model-card.json so the site shows the
// numbers the training scripts actually produced. Run after training: npm run sync-metrics
import { readFileSync, writeFileSync, existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const reports = join(here, "..", "..", "ml", "reports");
const out = join(here, "..", "data", "model-card.json");

function parseCsv(text) {
  const rows = [];
  let row = [], field = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (c === '"') quoted = false;
      else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") { row.push(field); field = ""; }
    else if (c === "\n") { row.push(field); rows.push(row); row = []; field = ""; }
    else if (c !== "\r") field += c;
  }
  if (field || row.length) { row.push(field); rows.push(row); }
  const [head, ...body] = rows;
  return body.filter((r) => r.length === head.length).map((r) => Object.fromEntries(head.map((h, i) => [h, r[i]])));
}

const card = {};
for (const name of ["baseline", "distilbert", "muril"]) {
  const f = join(reports, `metrics_${name}.json`);
  if (!existsSync(f)) continue;
  card[name] = JSON.parse(readFileSync(f, "utf8"));
  const errFile = join(reports, `errors_${name}.csv`);
  if (existsSync(errFile)) {
    const errors = parseCsv(readFileSync(errFile, "utf8"));
    card[name].failures = errors.slice(0, 40).map((e) => ({
      split: e.split, source: e.source, language: e.language,
      label: Number(e.label), prob: Number(Number(e.prob).toFixed(3)), text: e.text,
    }));
  }
}
for (const name of Object.keys(card)) {
  const training = join(reports, `${name}_training.json`);
  if (existsSync(training)) card[name].training = JSON.parse(readFileSync(training, "utf8"));
}
// The served model is the one with the best validation F1 (same rule as api/main.py).
card.primary = Object.keys(card).sort((a, b) => (card[b].training?.best_val_f1 ?? 0) - (card[a].training?.best_val_f1 ?? 0))[0];

mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, JSON.stringify(card, null, 2));
console.log(`wrote ${out} (${Object.keys(card).join(", ")})`);
