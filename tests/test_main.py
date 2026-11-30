from __future__ import annotations

import subprocess
from pathlib import Path

from grimoire_ocr.__main__ import main, run


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout


def init_repo(root: Path) -> None:
    git(root, "init", "-q", "-b", "main")
    git(root, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")


def count(root: Path) -> int:
    return int(git(root, "rev-list", "--count", "HEAD").strip())


def test_run_commits_once(consumer_root, make_notebook, stub_factory):
    make_notebook(consumer_root, "sub/nb")
    init_repo(consumer_root)
    before = count(consumer_root)
    assert run(consumer_root, stub_factory, push=False) == 0
    assert count(consumer_root) == before + 1
    assert git(consumer_root, "log", "-1", "--format=%an").strip() == "github-actions[bot]"
    assert git(consumer_root, "log", "-1", "--format=%s").startswith("ocr: My Notebook (3 pages, 3 OCRed)")
    files = git(consumer_root, "show", "--name-only", "--format=", "HEAD").split()
    assert {"sub/nb.md", "sub/nb.ocr.json", "sub/nb.pdf"} <= set(files)


def test_run_twice_is_noop(consumer_root, make_notebook, stub_factory, capsys):
    make_notebook(consumer_root, "sub/nb")
    init_repo(consumer_root)
    run(consumer_root, stub_factory, push=False)
    n = count(consumer_root)
    capsys.readouterr()
    assert run(consumer_root, stub_factory, push=False) == 0
    assert count(consumer_root) == n
    assert "nothing to do" in capsys.readouterr().out


def test_run_reports_failure_but_commits_others(consumer_root, make_notebook, stub, stub_factory):
    make_notebook(consumer_root, "a/good", pages=["A", "B"])
    make_notebook(consumer_root, "b/bad", pages=["X", "Y", "Z"])
    stub.fail_on_page = 3
    init_repo(consumer_root)
    before = count(consumer_root)
    assert run(consumer_root, stub_factory, push=False) == 1
    assert count(consumer_root) == before + 1
    files = git(consumer_root, "show", "--name-only", "--format=", "HEAD").split()
    assert sorted(files) == ["a/good.md", "a/good.ocr.json", "a/good.pdf"]


def test_multiple_notebooks_message(consumer_root, make_notebook, stub_factory):
    make_notebook(consumer_root, "a/one", pages=["A"])
    make_notebook(consumer_root, "b/two", pages=["B", "C"])
    init_repo(consumer_root)
    assert run(consumer_root, stub_factory, push=False) == 0
    msg = git(consumer_root, "log", "-1", "--format=%B").strip().splitlines()
    assert msg[0] == "ocr: 2 notebooks"
    assert msg[1] == ""
    assert len(msg) == 4
    assert all("pages," in m for m in msg[2:])


def test_push_retries_with_pull_rebase(consumer_root, make_notebook, stub_factory, tmp_path_factory):
    remote = tmp_path_factory.mktemp("remote")
    git(remote, "init", "-q", "--bare", "-b", "main")
    make_notebook(consumer_root, "sub/nb")
    init_repo(consumer_root)
    git(consumer_root, "remote", "add", "origin", str(remote))
    git(consumer_root, "push", "-q", "origin", "main")
    git(consumer_root, "branch", "-q", "--set-upstream-to=origin/main")
    other = tmp_path_factory.mktemp("other")
    git(other, "clone", "-q", str(remote), ".")
    (other / "x.txt").write_text("x")
    git(other, "add", "x.txt")
    git(other, "-c", "user.name=o", "-c", "user.email=o@o", "commit", "-q", "-m", "other")
    git(other, "push", "-q", "origin", "main")
    assert run(consumer_root, stub_factory, push=True) == 0
    assert git(remote, "log", "--format=%s", "main").splitlines()[0].startswith("ocr:")
    assert (consumer_root / "x.txt").exists()


def test_main_without_key_and_no_pending_is_ok(consumer_root, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert main(["--root", str(consumer_root), "--no-push"]) == 0


def test_main_missing_key_becomes_notebook_error(consumer_root, make_notebook, monkeypatch, capsys):
    make_notebook(consumer_root, "sub/nb")
    init_repo(consumer_root)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert main(["--root", str(consumer_root), "--no-push"]) == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().out


def test_config_error_returns_1(tmp_path, make_notebook, stub_factory, capsys):
    make_notebook(tmp_path, "nb")
    init_repo(tmp_path)
    assert run(tmp_path, stub_factory, push=False) == 1
    assert "config" in capsys.readouterr().out


def test_relative_root(consumer_root, make_notebook, stub_factory, monkeypatch):
    make_notebook(consumer_root, "s/a", pages=["A"])
    init_repo(consumer_root)
    before = count(consumer_root)
    monkeypatch.chdir(consumer_root.parent)
    assert run(Path(consumer_root.name), stub_factory, push=False) == 0
    assert count(consumer_root) == before + 1


def test_git_failure_reported(consumer_root, make_notebook, stub_factory, capsys):
    make_notebook(consumer_root, "s/a", pages=["A"])  # no git repo here
    assert run(consumer_root, stub_factory, push=False) == 1
    assert "grimoire-ocr: git" in capsys.readouterr().out


def test_detached_head_push_message(consumer_root, make_notebook, stub_factory, capsys, tmp_path_factory):
    remote = tmp_path_factory.mktemp("remote")
    git(remote, "init", "-q", "--bare", "-b", "main")
    make_notebook(consumer_root, "s/a", pages=["A"])
    init_repo(consumer_root)
    git(consumer_root, "remote", "add", "origin", str(remote))
    git(consumer_root, "checkout", "-q", "--detach")
    assert run(consumer_root, stub_factory, push=True) == 1
    assert "not on a branch" in capsys.readouterr().out


# --- remote tip sync and redo on conflict -------------------------------------------------

from grimoire_ocr.config import load_repo_config  # noqa: E402
from grimoire_ocr.ocr import OcrLine, OcrPageResult  # noqa: E402
from grimoire_ocr.process import process_notebook  # noqa: E402

ID = ["-c", "user.name=o", "-c", "user.email=o@o"]


def _other_transcriber(model: str, system_prompt: str):
    def transcribe(png: bytes, mime: str, page_num: int, total: int) -> OcrPageResult:
        return OcrPageResult(lines=[OcrLine("other side", (100, 100, 200, 900))], raw_text="other side")

    return transcribe


def _ocr_and_push(clone: Path, rel: str) -> None:
    """Simulate another run: OCR one notebook in `clone`, commit and push it."""
    git(clone, "pull", "-q", "--rebase")
    o = process_notebook(
        clone, clone / f"{rel}.grimoire.json", load_repo_config(clone), _other_transcriber
    )
    assert o.error is None
    git(clone, "add", "--", *[str(p.relative_to(clone)) for p in o.changed])
    git(clone, *ID, "commit", "-q", "-m", f"other ocr {rel}")
    git(clone, "push", "-q", "origin", "main")


def _seed_remote(consumer_root: Path, tmp_path_factory) -> Path:
    remote = tmp_path_factory.mktemp("remote")
    git(remote, "init", "-q", "--bare", "-b", "main")
    init_repo(consumer_root)
    git(consumer_root, "remote", "add", "origin", str(remote))
    git(consumer_root, "push", "-q", "origin", "main")
    git(consumer_root, "branch", "-q", "--set-upstream-to=origin/main")
    return remote


def _remote_files(remote: Path) -> set[str]:
    return set(git(remote, "ls-tree", "-r", "--name-only", "main").split())


def _remote_text(remote: Path, path: str) -> str:
    return git(remote, "show", f"main:{path}")


def test_stale_checkout_fetches_tip_first(consumer_root, make_notebook, stub, stub_factory, tmp_path_factory):
    make_notebook(consumer_root, "a/one", pages=["A"])
    make_notebook(consumer_root, "b/two", pages=["B", "C"])
    remote = _seed_remote(consumer_root, tmp_path_factory)
    other = tmp_path_factory.mktemp("other")
    git(other, "clone", "-q", str(remote), ".")
    _ocr_and_push(other, "a/one")  # the remote gained a/one's outputs; consumer is behind
    assert run(consumer_root, stub_factory, push=True) == 0
    assert stub.pages_called == [1, 2]  # only b/two was OCRed
    assert "other side" in _remote_text(remote, "a/one.md")
    assert "page B" in _remote_text(remote, "b/two.md")
    assert git(remote, "log", "-1", "--format=%s", "main").startswith("ocr: My Notebook (2 pages")


def test_conflict_mid_run_redoes_work_on_new_tip(consumer_root, make_notebook, stub, tmp_path_factory, capsys):
    make_notebook(consumer_root, "a/one", pages=["A"])
    make_notebook(consumer_root, "b/two", pages=["B", "C"])
    remote = _seed_remote(consumer_root, tmp_path_factory)
    other = tmp_path_factory.mktemp("other")
    git(other, "clone", "-q", str(remote), ".")
    fired = []

    def factory(model: str, system_prompt: str):
        inner = stub.factory(model, system_prompt)

        def transcribe(png: bytes, mime: str, page_num: int, total: int) -> OcrPageResult:
            if not fired:
                fired.append(True)
                _ocr_and_push(other, "a/one")  # conflicting outputs for the same notebook
            return inner(png, mime, page_num, total)

        return transcribe

    assert run(consumer_root, factory, push=True) == 0
    # round 1 OCRed a/one (1 page) + b/two (2 pages); round 2 only b/two
    assert stub.pages_called == [1, 1, 2, 1, 2]
    files = _remote_files(remote)
    assert {"a/one.md", "a/one.ocr.json", "a/one.pdf", "b/two.md", "b/two.ocr.json", "b/two.pdf"} <= files
    assert "other side" in _remote_text(remote, "a/one.md")
    assert "page B" in _remote_text(remote, "b/two.md")
    assert "redoing" in capsys.readouterr().out


def test_shallow_clone_push(consumer_root, make_notebook, stub, tmp_path_factory):
    make_notebook(consumer_root, "a/one", pages=["A"])
    remote = _seed_remote(consumer_root, tmp_path_factory)
    for i in range(3):  # some history so depth 1 actually cuts something
        (consumer_root / f"h{i}.txt").write_text(str(i))
        git(consumer_root, "add", f"h{i}.txt")
        git(consumer_root, *ID, "commit", "-q", "-m", f"h{i}")
    git(consumer_root, "push", "-q", "origin", "main")
    ci = tmp_path_factory.mktemp("ci")
    git(ci, "clone", "-q", "--depth", "1", f"file://{remote}", ".")
    assert git(ci, "rev-parse", "--is-shallow-repository").strip() == "true"
    other = tmp_path_factory.mktemp("other")
    git(other, "clone", "-q", str(remote), ".")

    def push_unrelated(name: str) -> None:
        git(other, "pull", "-q", "--rebase")
        (other / name).write_text(name)
        git(other, "add", name)
        git(other, *ID, "commit", "-q", "-m", name)
        git(other, "push", "-q", "origin", "main")

    push_unrelated("x.txt")  # ci checkout is now behind
    fired = []

    def factory(model: str, system_prompt: str):
        inner = stub.factory(model, system_prompt)

        def transcribe(png: bytes, mime: str, page_num: int, total: int) -> OcrPageResult:
            if not fired:
                fired.append(True)
                push_unrelated("y.txt")  # non-conflicting push mid-run: rebase in a shallow repo
            return inner(png, mime, page_num, total)

        return transcribe

    assert run(ci, factory, push=True) == 0
    assert stub.pages_called == [1]
    log = git(remote, "log", "--format=%s", "main").splitlines()
    assert log[0].startswith("ocr:") and log[1] == "y.txt" and log[2] == "x.txt"
    assert {"x.txt", "y.txt", "a/one.md", "a/one.ocr.json"} <= _remote_files(remote)


def test_no_push_never_resets(consumer_root, make_notebook, stub, stub_factory, tmp_path_factory):
    make_notebook(consumer_root, "a/one", pages=["A"])
    make_notebook(consumer_root, "b/two", pages=["B"])
    remote = _seed_remote(consumer_root, tmp_path_factory)
    other = tmp_path_factory.mktemp("other")
    git(other, "clone", "-q", str(remote), ".")
    _ocr_and_push(other, "a/one")
    head = git(consumer_root, "rev-parse", "HEAD").strip()
    assert run(consumer_root, stub_factory, push=False) == 0
    assert git(consumer_root, "rev-parse", "HEAD~1").strip() == head  # local commit on the old head
    assert sorted(stub.pages_called) == [1, 1]  # both notebooks OCRed locally


def test_commit_failure_names_commit(consumer_root, make_notebook, stub_factory, capsys):
    make_notebook(consumer_root, "s/a", pages=["A"])
    init_repo(consumer_root)
    hook = consumer_root / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\necho nope >&2\nexit 1\n")
    hook.chmod(0o755)
    assert run(consumer_root, stub_factory, push=False) == 1
    out = capsys.readouterr().out
    assert "grimoire-ocr: git commit failed: nope" in out
