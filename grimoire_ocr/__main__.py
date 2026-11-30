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


def _push(root: Path) -> bool:
    last = ""
    for attempt in range(PUSH_ATTEMPTS):
        r = _git(root, "push", check=False)
        if r.returncode == 0:
            return True
        last = (r.stderr or r.stdout).strip()
        if _git(root, "symbolic-ref", "-q", "HEAD", check=False).returncode != 0:
            print("grimoire-ocr: push failed: not on a branch; run the workflow from a branch")
            return False
        if attempt < PUSH_ATTEMPTS - 1:
            p = _git(
                root, "-c", f"user.name={BOT_NAME}", "-c", f"user.email={BOT_EMAIL}",
                "pull", "--rebase", check=False,
            )
            if p.returncode != 0:
                last = (p.stderr or p.stdout).strip()
                _git(root, "rebase", "--abort", check=False)
    print(f"grimoire-ocr: push failed: {last}")
    return False


def run(
    root: Path, make_transcriber: TranscriberFactory, push: bool = True, dpi: int = 200
) -> int:
    root = Path(root)
    pending = find_pending(root)
    if not pending:
        print("grimoire-ocr: nothing to do")
        return 0
    try:
        cfg = load_repo_config(root)
    except ConfigError as e:
        print(f"grimoire-ocr: config error: {e}")
        return 1

    outcomes = [process_notebook(root, p, cfg, make_transcriber, dpi=dpi) for p in pending]
    for o in outcomes:
        if o.error:
            print(f"{o.notebook}: ERROR {o.error}")
        else:
            print(f"{o.notebook}: {o.pages} pages, {len(o.ocr_pages)} OCRed, {len(o.cached_pages)} cached")

    done = [o for o in outcomes if not o.error and o.changed]
    failed = any(o.error for o in outcomes)
    if done:
        base = root.resolve()
        paths = [str(p.resolve().relative_to(base)) for o in done for p in o.changed]
        try:
            _git(root, "add", "--", *paths)
            if _git(root, "diff", "--cached", "--quiet", check=False).returncode != 0:
                _git(
                    root, "-c", f"user.name={BOT_NAME}", "-c", f"user.email={BOT_EMAIL}",
                    "commit", "-q", "-m", _commit_message(done),
                )
                if push and not _push(root):
                    return 1
        except subprocess.CalledProcessError as e:
            print(f"grimoire-ocr: git {e.cmd[1]} failed: {(e.stderr or e.stdout or '').strip()}")
            return 1
    return 1 if failed else 0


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
