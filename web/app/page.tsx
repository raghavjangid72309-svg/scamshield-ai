import Checker from "@/components/Checker";
import card from "@/data/model-card.json";

type Scores = {
  n: number;
  precision: number;
  recall: number;
  f1: number;
  false_positive_rate: number;
  confusion: { tn: number; fp: number; fn: number; tp: number };
};
type Failure = { split: string; source: string; language: string; label: number; prob: number; text: string };
type Report = {
  test: Scores;
  challenge: Scores;
  by_source: Record<string, Scores>;
  challenge_by_language: Record<string, Scores>;
  failures?: Failure[];
  training?: { best_val_f1: number };
};

const models = card as unknown as Record<string, Report | undefined> & { primary: string };
const NAMES: Record<string, string> = {
  muril: "Fine-tuned MuRIL",
  distilbert: "Fine-tuned DistilBERT",
  baseline: "TF-IDF baseline",
};
const order = ["muril", "distilbert", "baseline"].filter((k) => models[k]);
const primaryKey = models.primary;
const primary = models[primaryKey];
const pct = (x: number) => `${Math.round(x * 100)}%`;
const LANG: Record<string, string> = {
  en: "English", hi: "Hindi", hinglish: "Hinglish", bn_en: "Bengali-English", mr_en: "Marathi-English",
  ta_en: "Tamil-English", te_en: "Telugu-English",
};

function Confusion({ s, caption }: { s: Scores; caption: string }) {
  const c = s.confusion;
  return (
    <figure className="confusion">
      <table>
        <caption>{caption}</caption>
        <thead>
          <tr>
            <td />
            <th scope="col">Model said safe</th>
            <th scope="col">Model said scam</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">Actually safe</th>
            <td className="cell-good">{c.tn}</td>
            <td className="cell-bad">{c.fp}</td>
          </tr>
          <tr>
            <th scope="row">Actually scam</th>
            <td className="cell-bad">{c.fn}</td>
            <td className="cell-good">{c.tp}</td>
          </tr>
        </tbody>
      </table>
    </figure>
  );
}

export default function Home() {
  const failures = (primary?.failures ?? []).filter((f) => f.source !== "uci").slice(0, 6);

  return (
    <>
      <a className="skip" href="#message">
        Skip to the message box
      </a>
      <header className="site-header">
        <a href="#" className="wordmark" aria-label="ScamShield home">
          <svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true">
            <path d="M12 2.5 4 5.5v6c0 5 3.4 8.6 8 10 4.6-1.4 8-5 8-10v-6l-8-3Z" fill="none" stroke="currentColor" strokeWidth="2" />
            <path d="M8.5 12.5h7" stroke="var(--marker)" strokeWidth="4" strokeLinecap="round" />
          </svg>
          ScamShield
        </a>
        <nav aria-label="Sections">
          <a href="#how">How it works</a>
          <a href="#accuracy">Accuracy</a>
          <a href="#limits">Limits</a>
        </nav>
      </header>

      <main>
        <section className="hero" aria-labelledby="title">
          <div className="hero-copy">
            <h1 id="title">
              Check the message <span className="nowrap">before you pay.</span>
            </h1>
            <p className="lede">
              Paste an SMS or WhatsApp message in English, Hindi or Hinglish. A model trained on 5,700 real and
              Indian-style messages scores it and marks the words that gave it away.
            </p>
          </div>
          <Checker />
        </section>

        <section id="how" className="band" aria-labelledby="how-title">
          <h2 id="how-title">How it works</h2>
          <ol className="steps">
            <li>
              <h3>Collect messages</h3>
              <p>
                5,574 real English SMS from the UCI spam collection, plus 1,580 Indian bank, courier, job and
                bill messages in Hindi, Hinglish and four code-mixed styles, half of them genuine look-alikes.
              </p>
            </li>
            <li>
              <h3>Hide the giveaways</h3>
              <p>
                Links, phone numbers and long numbers are replaced with placeholders, and duplicates are dropped
                before splitting, so the model can&apos;t pass by memorising a URL.
              </p>
            </li>
            <li>
              <h3>Train a baseline</h3>
              <p>
                TF-IDF over words and character n-grams with logistic regression. Fast, explainable, and the bar
                the bigger model has to beat.
              </p>
            </li>
            <li>
              <h3>Fine-tune transformers</h3>
              <p>
                Multilingual DistilBERT and MuRIL, a model pre-trained on 17 Indian languages, each fine-tuned for
                three to four epochs on a laptop GPU. Whichever model scores best on validation gives the verdict.
              </p>
            </li>
            <li>
              <h3>Serve it</h3>
              <p>
                A FastAPI server loads both models and answers each check in well under a second. This page
                calls it directly.
              </p>
            </li>
          </ol>
        </section>

        {primary && (
          <section id="accuracy" className="band" aria-labelledby="acc-title">
            <h2 id="acc-title">How well it works</h2>
            <p className="section-lede">
              Scored on {primary.test.n.toLocaleString("en-IN")} held-out messages the models never saw, and on a
              separate set of {primary.challenge.n} hand-written messages with scam types that aren&apos;t in the
              training data at all, such as &ldquo;digital arrest&rdquo; calls and Telegram task jobs. The model
              this page uses is the one with the best validation score, picked before looking at either set.
            </p>

            <div className="table-wrap">
              <table className="metrics">
                <caption>Precision: of the messages flagged, how many were scams. Recall: of the scams, how many were caught.</caption>
                <thead>
                  <tr>
                    <th scope="col">Model</th>
                    <th scope="col">Set</th>
                    <th scope="col">Precision</th>
                    <th scope="col">Recall</th>
                    <th scope="col">F1</th>
                    <th scope="col">False alarms</th>
                  </tr>
                </thead>
                <tbody>
                  {order.flatMap((key) => {
                    const r = models[key]!;
                    const name = NAMES[key];
                    return (
                      [
                        ["Validation", null],
                        ["Test", r.test],
                        ["Challenge", r.challenge],
                      ] as const
                    ).map(([set, s]) =>
                      s === null ? (
                        <tr key={key + set} className={key === primaryKey ? "row-primary" : undefined}>
                          <th scope="row" rowSpan={3}>
                            {name}
                            {key === primaryKey && <span className="served">served</span>}
                          </th>
                          <td>Validation</td>
                          <td colSpan={2} className="muted">used to choose the model</td>
                          <td>{r.training?.best_val_f1.toFixed(2) ?? "–"}</td>
                          <td />
                        </tr>
                      ) : (
                          <tr key={key + set} className={key === primaryKey ? "row-primary" : undefined}>
                            <td>{set}</td>
                            <td>{pct(s.precision)}</td>
                            <td>{pct(s.recall)}</td>
                            <td>{s.f1.toFixed(2)}</td>
                            <td>{pct(s.false_positive_rate)}</td>
                          </tr>
                      ),
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="confusions">
              <Confusion s={primary.test} caption={`Test set, ${primary.test.n} messages`} />
              <Confusion s={primary.challenge} caption={`Challenge set, ${primary.challenge.n} messages`} />
            </div>

            <h3 className="sub-heading">By language, challenge set</h3>
            <ul className="langs">
              {Object.entries(primary.challenge_by_language).map(([lang, s]) => (
                <li key={lang}>
                  <span>{LANG[lang] ?? lang}</span>
                  <span>
                    caught {s.confusion.tp} of {s.confusion.tp + s.confusion.fn} scams, {s.confusion.fp} false
                    alarm{s.confusion.fp === 1 ? "" : "s"}
                  </span>
                </li>
              ))}
            </ul>

            {failures.length > 0 && (
              <>
                <h3 className="sub-heading">Where it gets it wrong</h3>
                <ul className="failures">
                  {failures.map((f) => (
                    <li key={f.text}>
                      <p className="failure-text">{f.text}</p>
                      <p className="failure-meta">
                        {f.label === 1 ? "A scam the model missed" : "A genuine message it flagged"}, scored{" "}
                        {pct(f.prob)} ({LANG[f.language] ?? f.language}, {f.split} set)
                      </p>
                    </li>
                  ))}
                </ul>
              </>
            )}
          </section>
        )}

        <section id="limits" className="band" aria-labelledby="limits-title">
          <h2 id="limits-title">What it can&apos;t do</h2>
          <ul className="limits">
            <li>
              The Indian messages were written by language models, not collected from real phones. Real scams are
              messier, and scores on real traffic will be lower.
            </li>
            <li>The English data is from 2011 UK SMS spam. Today&apos;s Indian scams look different.</li>
            <li>
              It reads only the words. Since links are hidden, it can&apos;t tell a real bank domain from a
              look-alike, so check the link yourself.
            </li>
            <li>
              Bengali, Marathi, Tamil and Telugu mixed with English have about 120 training examples each and no
              native-speaker review.
            </li>
            <li>A safe score is not a guarantee. Never share an OTP or UPI PIN, whatever any tool says.</li>
          </ul>
        </section>
      </main>

      <footer className="site-footer">
        <p>
          Built by Raghav Jangid. Scammed or unsure? Call the national cyber crime helpline{" "}
          <a href="tel:1930">1930</a> or report at{" "}
          <a href="https://cybercrime.gov.in" target="_blank" rel="noreferrer">
            cybercrime.gov.in
          </a>
          .
        </p>
      </footer>
    </>
  );
}
