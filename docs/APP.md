# Local Web App (Phase 8)

Fullcast includes a local web app bound strictly to `127.0.0.1` (zero API keys, zero paid services, zero external runtime calls).

> **Note on Phase 6:** Strong emotion (Chatterbox) is **postponed**. Both the backend API (`/api/health` returns `strong_emotion_available: false`, `/api/projects/<id>/generate` rejects `strong_emotion: true` with HTTP 400) and the UI clearly show it as **Unavailable (Phase 6 postponed)** and disabled.

## Exact command to open the app

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\fullcast.exe app
```

Then open **http://127.0.0.1:8765** in your browser. (Press `Ctrl+C` in PowerShell to stop.)

## Architecture

- **Backend (`src/fullcast/app/server.py`):** Python standard-library `ThreadingHTTPServer` bound strictly to `127.0.0.1`. Serves the built Vite bundle (`web/dist`), JSON APIs for import, cast editing, speaker review with neighbour propagation, emotion editing, global expressiveness, generation with progress/ETA/stop/resume, Phase 7 export (`.m4b`, MP3, timings JSON), and byte-range audio streaming (`Accept-Ranges: bytes`).
- **Frontend (`web/`):** Vite + React + TypeScript + hand-written CSS with warm paper/ink light theme, slate/amber dark theme, serif reader typography, accessible character colours, keyboard-driven **"Who said this?"** review (`1–9`, `J`, `K`, `U`), and responsive desktop + phone layouts.

## Measured results (Windows 10 Home, AMD Ryzen 5 4500U with Radeon Graphics)

- **App server peak memory (`bench/results/app_memory.json`):** **43 MB** (limit 700 MB Low Memory mode — 657 MB headroom).
- **Playwright E2E tests (`web/e2e/app.spec.ts`, installed Google Chrome):** Passed covering import, cast, speaker review, emotion view, Phase 6 postponed notice (disabled checkbox), dark/light theme toggle, listen/export view, and desktop (`1280×800`) + phone (`390×844`) screenshots.
- **Screenshot inspection fixes:** Adjusted the Cast view's `Active` pill width (`grid-template-columns: ... auto; justify-self: end`) and gave `Narrator` its own neutral swatch colour so it does not collide with the first character.
- **Backend API tests (`tests/test_app_api.py`):** 2 passed (health check reporting Phase 6 unavailable, import → cast edit → speaker correction → emotion edit → rejecting `strong_emotion: true`).
