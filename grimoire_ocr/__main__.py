"""Entry point: OCR pending notebooks, commit and push the result."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .config import ConfigError, load_repo_config
from .ocr import PageTranscriber, gemini_transcriber
from .process import NotebookOutcome, TranscriberFactory, find_pending, process_notebook

BOT_NAME = "github-actions[bot]"
BOT_EMAIL = "41898282+github-actions[bot]@users.noreply.github.com"
PUSH_ATTEMPTS = 3


def _git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=root, check=check, capture_output=True, text=True
    )


def _describe(o: NotebookOutcome) -> str:
    return f"{o.notebook} ({o.pages} pages, {len(o.ocr_pages)} OCRed)"


def _commit_message(done: list[NotebookOutcome]) -> str:
    if len(done) == 1:
        return f"ocr: {_describe(done[0])}"
    return f"ocr: {len(done)} notebooks\n\n" + "\n".join(_describe(o) for o in done)


def _git_id(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return _git(root, "-c", f"user.name={BOT_NAME}", "-c", f"user.email={BOT_EMAIL}", *args, check=check)


def _subcommand(cmd: object) -> str:
    """The git subcommand in a failed command line, skipping `-c key=value` options."""
    args = list(cmd)[1:] if isinstance(cmd, (list, tuple)) else []
    i = 0
    while i < len(args):
        if args[i] == "-c":
            i += 2
            continue
        return str(args[i])
    return "?"


def _out(r: subprocess.CompletedProcess) -> str:
    return (r.stderr or r.stdout or "").strip()


Upstream = tuple[str, str]  # (remote, refs/heads/<branch>)


def _upstream(root: Path) -> Upstream | None:
    """The current branch's upstream, or None when detached or not tracking a remote."""
    b = _git(root, "symbolic-ref", "-q", "--short", "HEAD", check=False)
    branch = b.stdout.strip()
    if b.returncode != 0 or not branch:
        return None
    remote = _git(root, "config", f"branch.{branch}.remote", check=False).stdout.strip()
    merge = _git(root, "config", f"branch.{branch}.merge", check=False).stdout.strip()
    if not remote or remote == "." or not merge:
        return None
    return remote, merge


def _fetch(root: Path, up: Upstream, shallow_ok: bool) -> subprocess.CompletedProcess:
    """Fetch the upstream branch into FETCH_HEAD.

    `shallow_ok` fetches only the tip when the clone is already shallow (the actions/checkout
    default); that is enough to reset onto. Before a rebase we fetch without a depth so the
    commits between our base and the new tip arrive and the merge base is known.
    """
    remote, merge = up
    args = ["fetch", "-q", remote, merge]
    if shallow_ok:
        s = _git(root, "rev-parse", "--is-shallow-repository", check=False)
        if s.stdout.strip() == "true":
            args = ["fetch", "-q", "--depth=1", remote, merge]
    return _git(root, *args, check=False)


def _sync_to_tip(root: Path, up: Upstream) -> bool:
    """Move the (disposable CI) checkout to the remote branch tip before looking for work."""
    f = _fetch(root, up, shallow_ok=True)
    if f.returncode != 0:
        print(f"grimoire-ocr: git fetch failed: {_out(f)}")
        return False
    r = _git(root, "reset", "-q", "--hard", "FETCH_HEAD", check=False)
    if r.returncode != 0:
        print(f"grimoire-ocr: git reset failed: {_out(r)}")
        return False
    return True


PUSHED, CONFLICT, FAILED = "pushed", "conflict", "failed"


def _push(root: Path, up: Upstream | None) -> str:
    if up is None:
        r = _git(root, "push", check=False)
        if r.returncode == 0:
            return PUSHED
        if _git(root, "symbolic-ref", "-q", "HEAD", check=False).returncode != 0:
            print("grimoire-ocr: push failed: not on a branch; run the workflow from a branch")
        else:
            print(f"grimoire-ocr: push failed: {_out(r)}")
        return FAILED
    remote, merge = up
    last = ""
    for attempt in range(PUSH_ATTEMPTS):
        r = _git(root, "push", "-q", remote, f"HEAD:{merge}", check=False)
        if r.returncode == 0:
            return PUSHED
        last = _out(r)
        if attempt == PUSH_ATTEMPTS - 1:
            break
        f = _fetch(root, up, shallow_ok=False)
        if f.returncode != 0:
            last = _out(f)
            break
        p = _git_id(root, "rebase", "-q", "FETCH_HEAD", check=False)
        if p.returncode != 0:
            _git(root, "rebase", "--abort", check=False)
            return CONFLICT
    print(f"grimoire-ocr: push failed: {last}")
    return FAILED


def _process_and_commit(
    root: Path, make_transcriber: TranscriberFactory, dpi: int
) -> tuple[int | None, bool]:
    """One pass over pending notebooks. Returns (exit code if finished, failed flag)."""
    pending = find_pending(root)
    if not pending:
        print("grimoire-ocr: nothing to do")
        return 0, False
    try:
        cfg = load_repo_config(root)
    except ConfigError as e:
        print(f"grimoire-ocr: config error: {e}")
        return 1, True

    outcomes = [process_notebook(root, p, cfg, make_transcriber, dpi=dpi) for p in pending]
    for o in outcomes:
        if o.error:
            print(f"{o.notebook}: ERROR {o.error}")
        else:
            print(f"{o.notebook}: {o.pages} pages, {len(o.ocr_pages)} OCRed, {len(o.cached_pages)} cached")

    done = [o for o in outcomes if not o.error and o.changed]
    failed = any(o.error for o in outcomes)
    if not done:
        return (1 if failed else 0), failed
    base = root.resolve()
    paths = [str(p.resolve().relative_to(base)) for o in done for p in o.changed]
    try:
        _git(root, "add", "--", *paths)
        if _git(root, "diff", "--cached", "--quiet", check=False).returncode == 0:
            return (1 if failed else 0), failed
        _git_id(root, "commit", "-q", "-m", _commit_message(done))
    except subprocess.CalledProcessError as e:
        print(f"grimoire-ocr: git {_subcommand(e.cmd)} failed: {(e.stderr or e.stdout or '').strip()}")
        return 1, True
    return None, failed  # committed; caller pushes


def run(
    root: Path, make_transcriber: TranscriberFactory, push: bool = True, dpi: int = 200
) -> int:
    root = Path(root)
    up = _upstream(root) if push else None
    rounds = PUSH_ATTEMPTS if up is not None else 1
    for _ in range(rounds):
        if up is not None and not _sync_to_tip(root, up):
            return 1
        code, failed = _process_and_commit(root, make_transcriber, dpi)
        if code is not None:
            return code
        if not push:
            return 1 if failed else 0
        status = _push(root, up)
        if status == PUSHED:
            return 1 if failed else 0
        if status == FAILED:
            return 1
        print("grimoire-ocr: the remote changed the same files; redoing on the new tip")
    print(f"grimoire-ocr: push failed: still conflicting after {rounds} rounds")
    return 1


def _gemini_factory(model: str, system_prompt: str) -> PageTranscriber:
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set (pass the gemini_api_key input)")
    return gemini_transcriber(key, model, system_prompt)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="grimoire_ocr", description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args(argv)
    return run(Path(a.root), _gemini_factory, push=not a.no_push, dpi=a.dpi)


if __name__ == "__main__":
    sys.exit(main())
