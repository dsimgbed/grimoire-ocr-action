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
