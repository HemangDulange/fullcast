import { useEffect, useMemo, useRef, useState } from "react";
import type {
  CastRole,
  Health,
  JobStatus,
  LineItem,
  ProjectMeta,
  TimingItem,
  VoiceInfo,
} from "./types";

type Tab = "import" | "cast" | "review" | "emotions" | "generate" | "listen";

const CHAR_COLORS = [
  "#b54524",
  "#2d6a8e",
  "#3b7a57",
  "#7b4b94",
  "#b07d1b",
  "#a63d63",
  "#3c6e71",
  "#5a54a4",
];

const SAMPLE_BOOK = `CHAPTER I

"My dear Mr. Bennet," said his lady to him one day, "have you heard that Netherfield Park is let at last?"

Mr. Bennet replied that he had not.

"But it is," returned she; "for Mrs. Long has just been here, and she told me all about it."

Mr. Bennet made no answer.

"Do not you want to know who has taken it?" cried his wife impatiently.

"You want to tell me, and I have no objection to hearing it."`;

function colorFor(name: string, names: string[]): string {
  if (!name || name === "Narrator") return "#6b7280";
  const idx = names.indexOf(name);
  return CHAR_COLORS[(idx >= 0 ? idx : 0) % CHAR_COLORS.length];
}

async function api<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data as T;
}

export function App() {
  const [theme, setTheme] = useState<"light" | "dark">("light");
  const [tab, setTab] = useState<Tab>("import");
  const [health, setHealth] = useState<Health | null>(null);
  const [voices, setVoices] = useState<VoiceInfo[]>([]);
  const [projects, setProjects] = useState<ProjectMeta[]>([]);
  const [active, setActive] = useState<ProjectMeta | null>(null);
  const [roles, setRoles] = useState<CastRole[]>([]);
  const [lines, setLines] = useState<LineItem[]>([]);
  const [timings, setTimings] = useState<TimingItem[]>([]);
  const [status, setStatus] = useState<JobStatus>({ status: "idle", stage: "idle", done: 0, total: 0 });
  const [toast, setToast] = useState<string>("");

  // Import form
  const [title, setTitle] = useState("Pride and Prejudice (Opening)");
  const [author, setAuthor] = useState("Jane Austen");
  const [bookText, setBookText] = useState(SAMPLE_BOOK);

  // Review state
  const [reviewCursor, setReviewCursor] = useState(0);
  const [lastPropCount, setLastPropCount] = useState<number | null>(null);

  // Generation settings
  const [mode, setMode] = useState<"low" | "fast">("low");
  const [strongSetting, setStrongSetting] = useState<"off" | "strong" | "more">("off");
  const [currentTime, setCurrentTime] = useState(0);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(""), 3200);
    return () => clearTimeout(t);
  }, [toast]);

  const showToast = (msg: string) => setToast(msg);

  useEffect(() => {
    api<Health>("/api/health").then((h) => {
      setHealth(h);
      setMode(h.default_mode);
    });
    api<{ voices: VoiceInfo[] }>("/api/voices").then((v) => setVoices(v.voices));
    api<{ projects: ProjectMeta[] }>("/api/projects").then((p) => {
      setProjects(p.projects);
      if (p.projects.length && !active) {
        selectProject(p.projects[p.projects.length - 1]);
      }
    });
  }, []);

  async function selectProject(p: ProjectMeta) {
    setActive(p);
    const [c, l, t, st] = await Promise.all([
      api<{ roles: CastRole[] }>(`/api/projects/${p.id}/cast`),
      api<{ lines: LineItem[] }>(`/api/projects/${p.id}/lines`),
      api<{ timings: TimingItem[] }>(`/api/projects/${p.id}/timings`),
      api<JobStatus>(`/api/projects/${p.id}/status`),
    ]);
    setRoles(c.roles);
    setLines(l.lines);
    setTimings(t.timings);
    setStatus(st);
    setReviewCursor(0);
  }

  useEffect(() => {
    if (!active || status.status !== "running") return;
    const id = setInterval(async () => {
      const st = await api<JobStatus>(`/api/projects/${active.id}/status`);
      setStatus(st);
      if (st.status !== "running") {
        const meta = await api<ProjectMeta>(`/api/projects/${active.id}`);
        setActive(meta);
        const t = await api<{ timings: TimingItem[] }>(`/api/projects/${active.id}/timings`);
        setTimings(t.timings);
      }
    }, 1000);
    return () => clearInterval(id);
  }, [active, status.status]);

  const speakerNames = useMemo(
    () => roles.filter((r) => r.name !== "Narrator").map((r) => r.name),
    [roles]
  );

  // Least sure lines first for "Who said this?"
  const reviewQueue = useMemo(
    () => [...lines].sort((a, b) => Number(a.confirmed) - Number(b.confirmed) || a.confidence - b.confidence),
    [lines]
  );
  const currentReview = reviewQueue[reviewCursor] || null;

  async function handleImport() {
    try {
      const meta = await api<ProjectMeta>("/api/import", {
        method: "POST",
        body: JSON.stringify({ title, author, text: bookText }),
      });
      setProjects((prev) => [...prev, meta]);
      await selectProject(meta);
      setTab("cast");
      showToast(`Imported “${meta.title}” (${meta.lines} lines).`);
    } catch (e) {
      showToast((e as Error).message);
    }
  }

  async function handleVoiceChange(roleName: string, voiceId: string) {
    if (!active) return;
    const updated = roles.map((r) => (r.name === roleName ? { ...r, voice: voiceId, chosen_by: "reader" } : r));
    setRoles(updated);
    const saved = await api<{ roles: CastRole[] }>(`/api/projects/${active.id}/cast`, {
      method: "PUT",
      body: JSON.stringify({ roles: updated }),
    });
    setRoles(saved.roles);
    showToast(`Saved ${voiceId} for ${roleName}.`);
  }

  async function handlePickSpeaker(line: LineItem, speaker: string) {
    if (!active) return;
    const res = await api<{ line: LineItem; updated_nearby: number }>(`/api/projects/${active.id}/speaker`, {
      method: "POST",
      body: JSON.stringify({ index: line.index, speaker }),
    });
    setLastPropCount(res.updated_nearby);
    const fresh = await api<{ lines: LineItem[] }>(`/api/projects/${active.id}/lines`);
    setLines(fresh.lines);
    showToast(
      res.updated_nearby > 0
        ? `Assigned ${speaker} (+${res.updated_nearby} nearby updated).`
        : `Assigned ${speaker}.`
    );
  }

  async function handleEmotionChange(line: LineItem, emotion: string, strength: number) {
    if (!active) return;
    const res = await api<{ line: LineItem }>(`/api/projects/${active.id}/emotion`, {
      method: "POST",
      body: JSON.stringify({ index: line.index, emotion, strength }),
    });
    setLines((prev) => prev.map((l) => (l.index === line.index ? res.line : l)));
  }

  async function handleExpressiveness(value: number) {
    if (!active) return;
    const meta = await api<ProjectMeta>(`/api/projects/${active.id}/expressiveness`, {
      method: "POST",
      body: JSON.stringify({ expressiveness: value }),
    });
    setActive(meta);
  }

  async function handleGenerate() {
    if (!active) return;
    const allowStrong =
      Boolean(health?.strong_emotion_available) &&
      (health?.strong_emotion_modes || []).includes(mode);
    const st = await api<JobStatus>(`/api/projects/${active.id}/generate`, {
      method: "POST",
      body: JSON.stringify({
        mode,
        strong_emotion_setting: allowStrong ? strongSetting : "off",
      }),
    });
    setStatus(st);
  }

  async function handleStop() {
    if (!active) return;
    await api(`/api/projects/${active.id}/stop`, { method: "POST" });
    showToast("Stop requested. Progress is cached.");
  }

  // Keyboard shortcuts for "Who said this?"
  useEffect(() => {
    if (tab !== "review" || !currentReview) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.target instanceof HTMLInputElement || ev.target instanceof HTMLTextAreaElement) return;
      if (ev.key === "j" || ev.key === "J") {
        setReviewCursor((c) => Math.min(reviewQueue.length - 1, c + 1));
      } else if (ev.key === "k" || ev.key === "K") {
        setReviewCursor((c) => Math.max(0, c - 1));
      } else if (ev.key === "u" || ev.key === "U") {
        setReviewCursor((c) => Math.min(reviewQueue.length - 1, c + 1));
      } else if (ev.key >= "1" && ev.key <= "9") {
        const sp = speakerNames[Number(ev.key) - 1];
        if (sp) handlePickSpeaker(currentReview, sp);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [tab, currentReview, reviewQueue.length, speakerNames]);

  const activeTiming = timings.find((t) => currentTime >= t.start && currentTime <= t.end);
  const progressPct = status.total > 0 ? Math.min(100, Math.round((100 * status.done) / status.total)) : 0;

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <h1>Fullcast</h1>
          <span>local full-cast audiobook studio</span>
        </div>
        <div className="topbar-right">
          {health && (
            <span className={`badge ${health.default_mode === "low" ? "warn" : "ok"}`}>
              {health.default_mode === "low" ? "Low Memory" : "Fast"} default · {health.free_ram_gb} GB free
            </span>
          )}
          <button
            className="btn"
            aria-label="Toggle theme"
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
          >
            {theme === "light" ? "Dark" : "Light"}
          </button>
        </div>
      </header>

      <nav className="nav" aria-label="Workflow steps">
        <button className={tab === "import" ? "active" : ""} onClick={() => setTab("import")}>
          1. Import
        </button>
        <button className={tab === "cast" ? "active" : ""} disabled={!active} onClick={() => setTab("cast")}>
          2. Cast
        </button>
        <button className={tab === "review" ? "active" : ""} disabled={!active} onClick={() => setTab("review")}>
          3. Who said this?
        </button>
        <button
          className={tab === "emotions" ? "active" : ""}
          disabled={!active}
          onClick={() => setTab("emotions")}
        >
          4. Emotions
        </button>
        <button
          className={tab === "generate" ? "active" : ""}
          disabled={!active}
          onClick={() => setTab("generate")}
        >
          5. Generate
        </button>
        <button className={tab === "listen" ? "active" : ""} disabled={!active} onClick={() => setTab("listen")}>
          6. Listen & Export
        </button>
      </nav>

      {tab === "import" && (
        <div className="grid-2">
          <section className="card">
            <h2>Import a book</h2>
            <p className="muted">
              Use Fullcast only for books you have the right to use. It runs locally on 127.0.0.1 and never
              bypasses DRM.
            </p>
            <label htmlFor="book-title">Title</label>
            <input id="book-title" type="text" value={title} onChange={(e) => setTitle(e.target.value)} />
            <label htmlFor="book-author">Author</label>
            <input id="book-author" type="text" value={author} onChange={(e) => setAuthor(e.target.value)} />
            <label htmlFor="book-text">Book text</label>
            <textarea id="book-text" value={bookText} onChange={(e) => setBookText(e.target.value)} />
            <div className="row">
              <button className="btn primary" onClick={handleImport}>
                Import book
              </button>
            </div>
          </section>

          <section className="card">
            <h2>Your projects</h2>
            {projects.length === 0 ? (
              <p className="muted">No books imported yet.</p>
            ) : (
              <div className="project-list">
                {projects.map((p) => (
                  <button
                    key={p.id}
                    className={`project-item ${active?.id === p.id ? "active" : ""}`}
                    onClick={() => selectProject(p)}
                  >
                    <strong>{p.title}</strong>
                    <div className="muted">
                      {p.author} · {p.chapters} ch · {p.lines} lines
                    </div>
                  </button>
                ))}
              </div>
            )}
          </section>
        </div>
      )}

      {tab === "cast" && active && (
        <section className="card">
          <h2>Cast — {active.title}</h2>
          <p className="muted">
            Only Kokoro&apos;s own voices and 50/50 blends are offered. Changes save straight to{" "}
            <code>cast.json</code>.
          </p>
          {roles.map((r) => (
            <div className="cast-row" key={r.name}>
              <span className="swatch" style={{ background: colorFor(r.name, speakerNames) }} />
              <div>
                <strong>{r.name}</strong>
                <div className="muted">
                  {r.lines} lines · {r.gender} · {r.age} · {r.chosen_by}
                </div>
              </div>
              <select
                aria-label={`Voice for ${r.name}`}
                value={r.voice}
                onChange={(e) => handleVoiceChange(r.name, e.target.value)}
              >
                {voices.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.id} ({v.accent} {v.gender}, {v.pitch.toFixed(0)} Hz{v.is_blend ? ", blend" : ""})
                  </option>
                ))}
              </select>
              <span className="badge">{r.active ? "Active" : "Inactive"}</span>
            </div>
          ))}
        </section>
      )}

      {tab === "review" && active && (
        <section className="card">
          <h2>Who said this?</h2>
          <p className="muted">
            Sorted least-sure first. Keys: <span className="kbd">1–9</span> pick speaker,{" "}
            <span className="kbd">J</span> next, <span className="kbd">K</span> previous,{" "}
            <span className="kbd">U</span> skip.
          </p>
          {currentReview ? (
            <>
              <div className="row">
                <span className="badge">
                  Line {reviewCursor + 1} of {reviewQueue.length}
                </span>
                <span className={`badge ${currentReview.confirmed ? "ok" : "warn"}`}>
                  {currentReview.confirmed
                    ? "Confirmed"
                    : `Confidence ${Math.round(currentReview.confidence * 100)}%`}
                </span>
                {lastPropCount !== null && (
                  <span className="badge ok">Updated {lastPropCount} nearby line(s)</span>
                )}
              </div>
              <div className="quote-box">“{currentReview.text}”</div>
              <div className="choices">
                {speakerNames.slice(0, 9).map((name, i) => (
                  <button
                    key={name}
                    className={`choice-btn ${currentReview.speaker === name ? "selected" : ""}`}
                    onClick={() => handlePickSpeaker(currentReview, name)}
                  >
                    <span className="kbd">{i + 1}</span>
                    {name}
                  </button>
                ))}
              </div>
              <div className="row">
                <button className="btn" onClick={() => setReviewCursor((c) => Math.max(0, c - 1))}>
                  Previous (K)
                </button>
                <button
                  className="btn"
                  onClick={() => setReviewCursor((c) => Math.min(reviewQueue.length - 1, c + 1))}
                >
                  Next (J)
                </button>
              </div>
            </>
          ) : (
            <p className="muted">No spoken lines found.</p>
          )}
        </section>
      )}

      {tab === "emotions" && active && (
        <section className="card">
          <h2>Emotions & expressiveness</h2>
          <label htmlFor="expr-slider">
            Global expressiveness: <strong>{active.expressiveness.toFixed(1)}</strong> (0 = calm narrator, 1 =
            normal, 1.5 = dramatic)
          </label>
          <input
            id="expr-slider"
            type="range"
            min="0"
            max="1.5"
            step="0.1"
            value={active.expressiveness}
            onChange={(e) => handleExpressiveness(Number(e.target.value))}
          />

          <div className="notice" role="note" aria-label="Strong emotion status">
            <strong>
              Strong emotion (Chatterbox q4):{" "}
              {health?.strong_emotion_available ? "Fast mode only" : "Unavailable"}.
            </strong>{" "}
            <span className="muted">{health?.strong_emotion_reason}</span>
          </div>

          <div style={{ marginTop: 14 }}>
            {lines.slice(0, 40).map((ln) => (
              <div className="emotion-row" key={ln.index}>
                <div>
                  <span
                    className="swatch"
                    style={{
                      display: "inline-block",
                      marginRight: 8,
                      background: colorFor(ln.speaker, speakerNames),
                    }}
                  />
                  <strong>{ln.speaker || "Unknown"}:</strong>{" "}
                  <span style={{ fontFamily: "var(--font-book)" }}>“{ln.text}”</span>
                </div>
                <select
                  aria-label={`Emotion for line ${ln.index + 1}`}
                  value={ln.emotion}
                  onChange={(e) => handleEmotionChange(ln, e.target.value, ln.strength || 0.6)}
                >
                  {(health?.emotions || ["neutral"]).map((em) => (
                    <option key={em} value={em}>
                      {em}
                    </option>
                  ))}
                </select>
                <input
                  type="range"
                  aria-label={`Strength for line ${ln.index + 1}`}
                  min="0"
                  max="1"
                  step="0.1"
                  value={ln.strength}
                  onChange={(e) => handleEmotionChange(ln, ln.emotion, Number(e.target.value))}
                />
                <span className="badge">{Math.round(ln.strength * 100)}%</span>
              </div>
            ))}
          </div>
        </section>
      )}

      {tab === "generate" && active && (
        <section className="card">
          <h2>Generate audiobook</h2>
          <p className="muted">
            Progress is cached line by line, so stopping and resuming keeps completed work.
          </p>
          <label htmlFor="mode-select">Memory mode</label>
          <select id="mode-select" value={mode} onChange={(e) => setMode(e.target.value as "low" | "fast")}>
            <option value="low">Low Memory (Kokoro int8, under 700 MB per stage)</option>
            <option value="fast">Fast (Kokoro fp32, under 1200 MB per stage)</option>
          </select>

          <div className="notice">
            <label htmlFor="strong-select" style={{ margin: 0 }}>
              Strong emotion (Chatterbox q4 · Perth watermark on)
            </label>
            <select
              id="strong-select"
              style={{ marginTop: 6 }}
              disabled={!(health?.strong_emotion_available && (health.strong_emotion_modes || []).includes(mode))}
              value={
                health?.strong_emotion_available && (health.strong_emotion_modes || []).includes(mode)
                  ? strongSetting
                  : "off"
              }
              onChange={(e) => setStrongSetting(e.target.value as "off" | "strong" | "more")}
            >
              <option value="off">Off (Phase 5 Kokoro only)</option>
              <option value="strong">Strong moments only (~26s extra per line)</option>
              <option value="more">More expressive lines (~26s extra per line)</option>
            </select>
            <div className="muted" style={{ marginTop: 6 }}>
              {mode === "low"
                ? "Disabled in Low Memory mode (conditional_decoder peaks at 813.8 MB > 700 MB limit). Switch to Fast mode to enable."
                : health?.strong_emotion_reason}
            </div>
          </div>

          <div className="row">
            <button className="btn primary" disabled={status.status === "running"} onClick={handleGenerate}>
              {status.status === "stopped" ? "Resume generation" : "Generate Chapter 1"}
            </button>
            {status.status === "running" && (
              <button className="btn" onClick={handleStop}>
                Stop
              </button>
            )}
          </div>

          <div className="progress-track" aria-label="Generation progress">
            <div className="progress-fill" style={{ width: `${progressPct}%` }} />
          </div>
          <div className="muted">
            Stage: <strong>{status.stage}</strong> · {status.done}/{status.total}
            {status.eta_seconds != null ? ` · ~${status.eta_seconds}s remaining` : ""}
          </div>
          {status.error && <div className="notice" style={{ color: "var(--accent)" }}>{status.error}</div>}
        </section>
      )}

      {tab === "listen" && active && (
        <section className="card">
          <h2>Listen & export — {active.title}</h2>
          {active.exports?.mp3 ? (
            <>
              <audio
                ref={audioRef}
                controls
                src={`/api/projects/${active.id}/audio/${active.exports.mp3}`}
                onTimeUpdate={(e) => setCurrentTime((e.target as HTMLAudioElement).currentTime)}
              />
              <div className="row">
                <a className="btn primary" href={`/api/projects/${active.id}/audio/${active.exports.m4b}`} download>
                  Download .m4b
                </a>
                <a className="btn" href={`/api/projects/${active.id}/audio/${active.exports.mp3}`} download>
                  Download MP3
                </a>
                <a className="btn" href={`/api/projects/${active.id}/audio/${active.exports.timings}`} download>
                  Timings JSON
                </a>
              </div>
            </>
          ) : (
            <p className="muted">Generate Chapter 1 first to listen and download exports.</p>
          )}

          <div style={{ marginTop: 16 }}>
            {lines.map((ln) => {
              const isCurrent = activeTiming?.quote === ln.quote;
              return (
                <div
                  key={ln.index}
                  className={`reader-line ${isCurrent ? "current" : ""}`}
                  style={{ borderLeftColor: colorFor(ln.speaker, speakerNames) }}
                >
                  <strong>{ln.speaker || "Narrator"}</strong>{" "}
                  <span className="badge">{ln.emotion}</span>
                  <div>“{ln.text}”</div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {toast && (
        <div className="toast" role="status">
          {toast}
        </div>
      )}
    </div>
  );
}
