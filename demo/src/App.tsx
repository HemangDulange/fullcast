import { useEffect, useMemo, useRef, useState } from "react";

interface CastMember {
  name: string;
  voice: string;
  color: string;
}

interface SceneLine {
  index: number;
  speaker: string;
  emotion: string;
  strength: number;
  confidence: number;
  verb: string;
  text: string;
  fullcast: { start: number; end: number };
  single: { start: number; end: number };
}

interface Scene {
  id: string;
  title: string;
  author: string;
  year: number;
  chapter: string;
  note: string;
  cast: CastMember[];
  fullcast_audio: string;
  single_audio: string;
  lines: SceneLine[];
}

interface ScenesData {
  phase6_done: boolean;
  phase6_note: string;
  labels_note: string;
  scenes: Scene[];
}

interface TestClip {
  id: string;
  audio: string;
  voice: string;
  verb: string;
  text: string;
  intended_emotion: string;
  strength: number;
}

const EMOTIONS = ["neutral", "angry", "sad", "happy", "afraid", "surprised", "tender", "sarcastic"];

export function App() {
  const [theme, setTheme] = useState<"light" | "dark">("light");
  const [view, setView] = useState<"scenes" | "test">("scenes");
  const [data, setData] = useState<ScenesData | null>(null);
  const [clips, setClips] = useState<TestClip[]>([]);
  const [sceneIdx, setSceneIdx] = useState(0);
  const [mode, setMode] = useState<"fullcast" | "single">("fullcast");
  const [filterSpeaker, setFilterSpeaker] = useState<string | null>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const pendingSeekRef = useRef<number | null>(null);

  // Blind listening test state
  const [guesses, setGuesses] = useState<Record<string, string>>({});
  const [naturalness, setNaturalness] = useState<Record<string, number>>({});
  const [notes, setNotes] = useState<Record<string, string>>({});
  const [revealed, setRevealed] = useState(false);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    const base = import.meta.env.BASE_URL;
    fetch(`${base}data/scenes.json`)
      .then((r) => r.json())
      .then((d: ScenesData) => setData(d));
    fetch(`${base}data/listening_test.json`)
      .then((r) => r.json())
      .then((d: { clips: TestClip[] }) => setClips(d.clips));
  }, []);

  const scene = data?.scenes[sceneIdx] || null;
  const castByName = useMemo(() => {
    const m: Record<string, CastMember> = {};
    scene?.cast.forEach((c) => (m[c.name] = c));
    return m;
  }, [scene]);

  const activeLine = useMemo(() => {
    if (!scene) return null;
    return (
      scene.lines.find((ln) => {
        const t = mode === "fullcast" ? ln.fullcast : ln.single;
        return currentTime >= t.start && currentTime <= t.end + 0.15;
      }) || scene.lines[0] || null
    );
  }, [scene, mode, currentTime]);

  function handleModeSwitch(next: "fullcast" | "single") {
    if (next === mode || !scene) return;
    const targetStart = activeLine ? activeLine[next].start : 0;
    pendingSeekRef.current = targetStart;
    setMode(next);
    setCurrentTime(targetStart);
  }

  function handleJumpToLine(ln: SceneLine) {
    const start = ln[mode].start;
    setCurrentTime(start);
    if (audioRef.current) {
      audioRef.current.currentTime = start;
      audioRef.current.play().catch(() => {});
    }
  }

  function handleExportRatings() {
    const payload = {
      exported_at: new Date().toISOString(),
      total_clips: clips.length,
      ratings: clips.map((c) => ({
        id: c.id,
        verb: c.verb,
        voice: c.voice,
        guessed_emotion: guesses[c.id] || "",
        naturalness_1_to_5: naturalness[c.id] || null,
        note: notes[c.id] || "",
        intended_emotion: c.intended_emotion,
      })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2) + "\n"], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "emotion-ratings.json";
    a.click();
    URL.revokeObjectURL(url);
    setRevealed(true);
  }

  const base = import.meta.env.BASE_URL;
  const visibleLines = scene
    ? scene.lines.filter((ln) => !filterSpeaker || ln.speaker === filterSpeaker)
    : [];

  return (
    <div className="shell">
      <header className="topbar">
        <div>
          <h1>Fullcast Demo</h1>
          <div className="muted">Public-domain full-cast audiobooks · local Kokoro voices</div>
        </div>
        <button className="btn" onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}>
          {theme === "light" ? "Dark" : "Light"}
        </button>
      </header>

      {data && (
        <div className="banner" role="note">
          <strong>Disclosure:</strong> {data.phase6_note} {data.labels_note}
        </div>
      )}

      <nav className="tabs" aria-label="Demo sections">
        <button className={`btn ${view === "scenes" ? "active" : ""}`} onClick={() => setView("scenes")}>
          5 Public-Domain Scenes
        </button>
        <button className={`btn ${view === "test" ? "active" : ""}`} onClick={() => setView("test")}>
          Listening Test (20 clips)
        </button>
      </nav>

      {view === "scenes" && scene && (
        <>
          <div className="tabs" aria-label="Choose a book scene">
            {data?.scenes.map((sc, i) => (
              <button
                key={sc.id}
                className={`btn ${sceneIdx === i ? "active" : ""}`}
                onClick={() => {
                  setSceneIdx(i);
                  setFilterSpeaker(null);
                  setCurrentTime(0);
                }}
              >
                {sc.title}
              </button>
            ))}
          </div>

          <section className="card">
            <h2>
              {scene.title} <span className="muted">({scene.author}, {scene.year})</span>
            </h2>
            <div className="muted">
              {scene.chapter} · {scene.note}
            </div>

            <div className="controls">
              <button
                className={`btn ${mode === "fullcast" ? "primary" : ""}`}
                onClick={() => handleModeSwitch("fullcast")}
              >
                Full cast
              </button>
              <button
                className={`btn ${mode === "single" ? "primary" : ""}`}
                onClick={() => handleModeSwitch("single")}
              >
                Single narrator
              </button>
              <span className="muted">
                Switches at the same line ({activeLine ? `line ${activeLine.index + 1}` : "start"})
              </span>
            </div>

            <audio
              ref={audioRef}
              controls
              src={`${base}${mode === "fullcast" ? scene.fullcast_audio : scene.single_audio}`}
              onLoadedMetadata={() => {
                if (pendingSeekRef.current !== null && audioRef.current) {
                  audioRef.current.currentTime = pendingSeekRef.current;
                  pendingSeekRef.current = null;
                }
              }}
              onTimeUpdate={(e) => setCurrentTime((e.target as HTMLAudioElement).currentTime)}
            />

            <div className="cast-chips" aria-label="Filter by character">
              <button
                className={`chip ${filterSpeaker === null ? "selected" : ""}`}
                onClick={() => setFilterSpeaker(null)}
              >
                All characters
              </button>
              {scene.cast.map((c) => (
                <button
                  key={c.name}
                  className={`chip ${filterSpeaker === c.name ? "selected" : ""}`}
                  onClick={() => setFilterSpeaker(filterSpeaker === c.name ? null : c.name)}
                >
                  <span className="dot" style={{ background: c.color }} />
                  {c.name} <span className="muted">({c.voice})</span>
                </button>
              ))}
            </div>

            {visibleLines.map((ln) => {
              const member = castByName[ln.speaker];
              const isCurrent = activeLine?.index === ln.index;
              return (
                <div
                  key={ln.index}
                  className={`line-row ${isCurrent ? "current" : ""}`}
                  style={{ borderLeftColor: member?.color || "#6b7280" }}
                  onClick={() => handleJumpToLine(ln)}
                >
                  <div className="line-meta">
                    <strong>{ln.speaker}</strong>
                    <span className="badge">{ln.emotion}</span>
                    <span className="badge">strength {Math.round(ln.strength * 100)}%</span>
                    <span className="badge">conf {Math.round(ln.confidence * 100)}%</span>
                    <span className="badge">verb: {ln.verb}</span>
                  </div>
                  <div className="line-text">{ln.text}</div>
                </div>
              );
            })}
          </section>
        </>
      )}

      {view === "test" && (
        <section className="card">
          <h2>Blind Emotion Listening Test</h2>
          <p className="muted">
            Guess the intended emotion and rate naturalness (1–5) for each of the 20 clips. Intended emotions
            stay hidden until you export <code>emotion-ratings.json</code>.
          </p>
          <div className="controls">
            <button className="btn primary" onClick={handleExportRatings}>
              Export emotion-ratings.json
            </button>
            <span className="muted">
              Rated {Object.keys(guesses).length} / {clips.length}
            </span>
          </div>

          {clips.map((c, idx) => (
            <div className="clip-card" key={c.id}>
              <div className="line-meta">
                <strong>Clip {idx + 1}</strong>
                <span className="badge">verb: {c.verb}</span>
                {revealed && <span className="badge">intended: {c.intended_emotion}</span>}
              </div>
              <div className="line-text" style={{ marginBottom: 6 }}>
                “{c.text}”
              </div>
              <audio controls preload="none" src={`${base}${c.audio}`} />
              <div className="clip-grid">
                <select
                  aria-label={`Guessed emotion for ${c.id}`}
                  value={guesses[c.id] || ""}
                  onChange={(e) => setGuesses((g) => ({ ...g, [c.id]: e.target.value }))}
                >
                  <option value="">Choose emotion…</option>
                  {EMOTIONS.map((em) => (
                    <option key={em} value={em}>
                      {em}
                    </option>
                  ))}
                </select>
                <select
                  aria-label={`Naturalness for ${c.id}`}
                  value={naturalness[c.id] || ""}
                  onChange={(e) => setNaturalness((n) => ({ ...n, [c.id]: Number(e.target.value) }))}
                >
                  <option value="">Naturalness (1–5)…</option>
                  {[1, 2, 3, 4, 5].map((v) => (
                    <option key={v} value={v}>
                      {v} / 5
                    </option>
                  ))}
                </select>
              </div>
              <div style={{ marginTop: 8 }}>
                <input
                  type="text"
                  placeholder="Optional note…"
                  value={notes[c.id] || ""}
                  onChange={(e) => setNotes((n) => ({ ...n, [c.id]: e.target.value }))}
                />
              </div>
            </div>
          ))}
        </section>
      )}
    </div>
  );
}
