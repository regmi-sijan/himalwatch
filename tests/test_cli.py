import pytest

from himalwatch.cli import main


@pytest.mark.parametrize("existing_file", ["himalwatch.db", "notes.txt"])
def test_demo_preserves_nonempty_folders(tmp_path, existing_file):
    contents = tmp_path / existing_file
    contents.write_bytes(b"keep this")

    with pytest.raises(SystemExit, match="Demo folder is not empty"):
        main(["--project", str(tmp_path), "demo"])

    assert list(tmp_path.iterdir()) == [contents]
    assert contents.read_bytes() == b"keep this"


@pytest.mark.parametrize("make_folder", [False, True])
def test_demo_initializes_new_or_empty_folder(tmp_path, monkeypatch, make_folder):
    from himalwatch import run

    root = tmp_path / "demo"
    if make_folder:
        root.mkdir()

    def initialized(project, today):
        assert project == root
        assert (root / "config.yaml").read_text().startswith("source: simulated\n")
        raise SystemExit("demo initialized")

    monkeypatch.setattr(run, "Watch", initialized)
    with pytest.raises(SystemExit, match="demo initialized"):
        main(["--project", str(root), "demo"])
