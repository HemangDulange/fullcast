from fullcast.cli import main


def test_import_summary(tmp_path, capsys):
    f = tmp_path / "b.txt"
    f.write_text("CHAPTER I\n\n“Yes,” he said.\n\nCHAPTER II\n\n“How odd!” thought Ann.\n", encoding="utf-8")
    assert main(["import", str(f)]) == 0
    out = capsys.readouterr().out
    assert "1 speech" in out and "1 thought" in out


def test_problems_are_explained_without_a_traceback(tmp_path, capsys):
    f = tmp_path / "b.epub"
    f.write_bytes(b"nope")
    assert main(["import", str(f)]) == 1
    assert main(["import", str(tmp_path / "missing.txt")]) == 1
    err = capsys.readouterr().err
    assert "valid EPUB" in err and "no file" in err


def test_speakers_explains_a_missing_model(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("FULLCAST_MODELS", str(tmp_path))
    f = tmp_path / "b.txt"
    f.write_text("“Yes,” said Tom Reed.", encoding="utf-8")
    assert main(["speakers", str(f)]) == 1
    assert "model is missing" in capsys.readouterr().err


def test_emotions_explains_a_missing_model(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("FULLCAST_MODELS", str(tmp_path))
    f = tmp_path / "b.txt"
    f.write_text("“Yes,” said Tom Reed.", encoding="utf-8")
    assert main(["emotions", str(f)]) == 1
    assert "model is missing" in capsys.readouterr().err


def test_cast_explains_a_missing_model(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("FULLCAST_MODELS", str(tmp_path))
    f = tmp_path / "b.txt"
    f.write_text("“Yes,” said Tom Reed.", encoding="utf-8")
    assert main(["cast", str(f)]) == 1
    assert "model is missing" in capsys.readouterr().err


def test_cast_reuses_existing_cast_without_model(tmp_path, capsys, monkeypatch):
    from fullcast.casting.cast import Cast, Role

    monkeypatch.setenv("FULLCAST_MODELS", str(tmp_path))
    f = tmp_path / "b.txt"
    f.write_text("“Yes,” said Tom Reed.", encoding="utf-8")
    out = tmp_path / "b.cast.json"
    Cast("b", [Role("Narrator", [], "U", "adult", [], 0, "bm_george")]).save(out)
    assert main(["cast", str(f), "--out", str(out)]) == 0
    assert "Reusing existing cast" in capsys.readouterr().out
