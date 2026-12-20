# Agent Rules

- Before each task, read `HANDOFF.md`, `SPEC.md`, `PROGRESS.md` and `DECISIONS.md`. Where `SPEC.md`'s standing rules disagree with `AGENTS.md`, `AGENTS.md` wins.
- This is Windows 10, PowerShell, Ryzen 5 4500U, no GPU, 8 GB RAM. Always use `.\.venv\Scripts\python.exe`. Run only one heavy job at a time.
- Do one phase per conversation. A phase is done only when its "Done when" checks in `SPEC.md` pass and `pytest`, `ruff check`, `ruff format --check` and `mypy` are clean.
- One known exception: `tests/test_scene_chapter20.py::test_the_known_mistakes_are_gone` fails on this laptop. Never edit, skip or xfail it. Any other failure must be fixed.
- Never delete, skip or weaken a test. Never raise a memory limit.
- Never invent a number. Every figure must come from a committed result file and say which computer it was measured on. If a target is missed, report the real number.
- Never run `bench/phase2_final.py` or `bench/phase2_validate.py`. Never tune anything against test or held-out results.
- You cannot hear. Never say audio sounds good. List what I must judge by ear.
- Use only the voice model's own voices and blends. Never clone a real person's voice.
- Never commit models, datasets, whole audiobooks or secrets.
- No API keys or paid services. No placeholders or stub functions in finished work.
- Jobs longer than 5 minutes must save progress and be able to resume.
- Work only inside this folder. Make small commits. Never force-push.
- Make sensible choices yourself and log each one in `DECISIONS.md`.
- At the end of a phase, update `PROGRESS.md` and `HANDOFF.md`, commit, and push `main`.
