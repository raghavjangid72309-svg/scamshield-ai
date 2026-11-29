"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { API_URL, highlight, predict, type Prediction } from "@/lib/api";
import { examples, heroDemo } from "@/lib/examples";

type Status = "idle" | "typing" | "checking" | "done" | "error";

const MODEL_NAMES: Record<string, string> = {
  "muril-indian": "Fine-tuned MuRIL",
  "distilbert-multilingual": "Fine-tuned DistilBERT",
  "tfidf-logreg": "TF-IDF baseline",
};

function tone(p: number) {
  if (p >= 0.5) return "scam";
  if (p >= 0.25) return "warn";
  return "safe";
}

export default function Checker() {
  const [text, setText] = useState("");
  const [status, setStatus] = useState<Status>("idle");
  const [result, setResult] = useState<Prediction | null>(null);
  const [checkedText, setCheckedText] = useState("");
  const [error, setError] = useState("");
  const typingRef = useRef<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const resultRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const run = useCallback(async (value: string, scroll = false) => {
    const message = value.trim();
    if (!message) {
      setError("Paste a message first. Any SMS, WhatsApp or e-mail text works.");
      setStatus("error");
      return;
    }
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setStatus("checking");
    setError("");
    try {
      const res = await predict(message, ctrl.signal);
      setResult(res);
      setCheckedText(message);
      setStatus("done");
      if (scroll) resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) {
      if ((e as Error).name === "AbortError") return;
      setError(
        e instanceof TypeError
          ? `The model server at ${API_URL} isn't answering. Start it with "uvicorn api.main:app --port 8000" and try again.`
          : (e as Error).message,
      );
      setStatus("error");
    }
  }, []);

  const stopTyping = useCallback(() => {
    if (typingRef.current !== null) {
      window.clearInterval(typingRef.current);
      typingRef.current = null;
    }
  }, []);

  // The one orchestrated moment: type a real scam message in, then score it with the real model.
  useEffect(() => {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let i = 0;
    const start = window.setTimeout(() => {
      if (reduce) {
        setText(heroDemo);
        run(heroDemo);
        return;
      }
      setStatus("typing");
      typingRef.current = window.setInterval(() => {
        i += 2;
        setText(heroDemo.slice(0, i));
        if (i >= heroDemo.length) {
          stopTyping();
          run(heroDemo);
        }
      }, 22);
    }, reduce ? 0 : 500);
    return () => {
      window.clearTimeout(start);
      stopTyping();
    };
  }, [run, stopTyping]);

  const takeOver = () => {
    if (status === "typing") {
      stopTyping();
      setStatus("idle");
    }
  };

  const pickExample = (value: string) => {
    stopTyping();
    setText(value);
    run(value, true);
  };

  const p = result?.scam_probability ?? 0;
  const runs = result ? highlight(checkedText, result.scam_signals, result.safe_signals) : [];
  let markIndex = 0;

  return (
    <>
      <div className="checker">
        <label htmlFor="message" className="bubble-label">
          Message you received
        </label>
        <div className={`bubble ${status === "typing" ? "is-typing" : ""}`}>
          <textarea
            id="message"
            ref={inputRef}
            value={text}
            rows={6}
            maxLength={2000}
            placeholder="Paste the SMS or WhatsApp message here"
            onFocus={takeOver}
            onChange={(e) => {
              takeOver();
              setText(e.target.value);
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) run(text, true);
            }}
          />
          <span className="bubble-count" aria-hidden="true">
            {text.length}/2000
          </span>
        </div>
        <div className="checker-actions">
          <button
            type="button"
            className="btn-primary"
            onClick={() => run(text, true)}
            disabled={status === "checking"}
          >
            {status === "checking" ? "Checking…" : "Check message"}
          </button>
          <button
            type="button"
            className="btn-quiet"
            onClick={() => {
              stopTyping();
              setText("");
              setResult(null);
              setStatus("idle");
              inputRef.current?.focus();
            }}
          >
            Clear
          </button>
          <span className="kbd-hint">or press Ctrl + Enter</span>
        </div>
        <div className="examples" role="group" aria-label="Try an example message">
          <span className="examples-label">Try one:</span>
          {examples.map((ex) => (
            <button key={ex.label} type="button" className="chip" onClick={() => pickExample(ex.text)}>
              {ex.label}
            </button>
          ))}
        </div>
        <p className="form-status" role="status" aria-live="polite">
          {status === "error" ? error : ""}
        </p>
      </div>

      <div ref={resultRef} className="result-anchor" />
      {result && (
        <section className={`result tone-${tone(p)}`} aria-label="Result" key={checkedText + p}>
          <div className="result-message">
            <h2 className="result-heading">What the model noticed</h2>
            <p className="marked" lang={/[ऀ-ॿ]/.test(checkedText) ? "hi" : "en"}>
              {runs.map((r, i) =>
                r.kind ? (
                  <mark
                    key={i}
                    className={`hl hl-${r.kind}`}
                    style={{ "--d": `${(markIndex++) * 90 + 250}ms` } as React.CSSProperties}
                    title={`${r.kind === "scam" ? "Raised" : "Lowered"} the score (${r.weight?.toFixed(2)})`}
                  >
                    {r.text}
                  </mark>
                ) : (
                  <span key={i}>{r.text}</span>
                ),
              )}
            </p>
            <ul className="legend">
              <li>
                <span className="swatch swatch-scam" /> Words that made it look more like a scam
              </li>
              <li>
                <span className="swatch swatch-safe" /> Words that made it look ordinary
              </li>
            </ul>
            <p className="footnote">
              Highlights come from the baseline model&apos;s learned weights. Links, phone numbers and long
              numbers are hidden from both models, so they judge the wording, not the URL.
            </p>
          </div>

          <div className="result-verdict">
            <p className="verdict">{result.verdict}</p>
            <div
              className="ruler"
              role="meter"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(p * 100)}
              aria-label="Scam probability"
            >
              <div className="ruler-track">
                <div className="ruler-fill" style={{ "--p": p } as React.CSSProperties} />
                <div className="ruler-threshold" title="Decision threshold: 50%" />
              </div>
              <div className="ruler-scale" aria-hidden="true">
                <span>0</span>
                <span>25</span>
                <span>50</span>
                <span>75</span>
                <span>100</span>
              </div>
              <p className="ruler-value">
                <strong>{Math.round(p * 100)}%</strong> chance this is a scam
              </p>
            </div>

            <h3 className="sub-heading">Both models</h3>
            <dl className="models">
              {result.scores.map((s) => (
                <div key={s.name} className="model-row">
                  <dt>{MODEL_NAMES[s.name] ?? s.name}</dt>
                  <dd>
                    <span className="model-bar" style={{ "--p": s.scam_probability } as React.CSSProperties} />
                    <span className="model-num">{Math.round(s.scam_probability * 100)}%</span>
                  </dd>
                </div>
              ))}
            </dl>
            {result.scores.length > 1 &&
              new Set(result.scores.map((s) => s.label)).size > 1 && (
                <p className="disagree">
                  The two models disagree. Treat the message as suspicious until you&apos;ve checked with the sender
                  another way.
                </p>
              )}
            {result.scores.length === 1 && (
              <p className="footnote">
                This server runs the baseline only, to fit a free host. Run the project locally to compare it with
                the fine-tuned transformers.
              </p>
            )}

            {result.label === "scam" ? (
              <div className="advice">
                <h3 className="sub-heading">Before you do anything</h3>
                <ul>
                  <li>Don&apos;t pay, scan a QR code, or share an OTP or PIN.</li>
                  <li>Call the bank or company on the number printed on your card or their official app.</li>
                  <li>
                    Lost money? Call <a href="tel:1930">1930</a> or report at{" "}
                    <a href="https://cybercrime.gov.in" target="_blank" rel="noreferrer">
                      cybercrime.gov.in
                    </a>{" "}
                    within hours, not days.
                  </li>
                </ul>
              </div>
            ) : (
              <p className="footnote">
                A low score isn&apos;t a guarantee. If a message asks for money or a code, check with the sender
                another way.
              </p>
            )}
            <p className="meta-line">Answered in {Math.round(result.latency_ms)} ms by a model running on this server.</p>
          </div>
        </section>
      )}
    </>
  );
}
