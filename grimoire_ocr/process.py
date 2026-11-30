"""Per-notebook pipeline: OCR changed pages, embed text layer, write markdown and cache."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

from .cache import OcrCache, PageEntry, load_cache, plan_pages, save_cache
from .config import RepoConfig, prompt_sha256, resolve_prompt
from .ocr import (
    OcrPageResult,
    PageTranscriber,
    embed_text_layer,
    lines_to_markdown,
    render_pages,
)

TranscriberFactory = Callable[[str, str], PageTranscriber]
INFO_SUFFIX = ".grimoire.json"


@dataclass
class NotebookOutcome:
    info_path: Path
    pages: int = 0
    ocr_pages: list[int] = field(default_factory=list)
    cached_pages: list[int] = field(default_factory=list)
    changed: list[Path] = field(default_factory=list)
    error: str | None = None
    notebook: str = ""


def sibling_paths(info_path: Path) -> tuple[Path, Path, Path]:
    name = info_path.name
    stem = name[: -len(INFO_SUFFIX)] if name.endswith(INFO_SUFFIX) else info_path.stem
    d = info_path.parent
    return d / f"{stem}.pdf", d / f"{stem}.md", d / f"{stem}.ocr.json"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def find_pending(root: Path) -> list[Path]:
    pending: list[Path] = []
    for info in root.rglob(f"*{INFO_SUFFIX}"):
        if ".git" in info.relative_to(root).parts or not info.is_file():
            continue
        try:
            data = info.read_bytes()
            doc = json.loads(data)
        except (OSError, ValueError):
            pending.append(info)  # unreadable: let process_notebook report it
            continue
        if isinstance(doc, dict) and doc.get("ocr") is False:
            continue
        cache = load_cache(sibling_paths(info)[2])
        if cache is None or cache.info_sha256 != _sha(data):
            pending.append(info)
    return sorted(pending)


def _scalar(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    s = json.dumps("" if v is None else str(v), ensure_ascii=False)
    for ch in ("\u2028", "\u2029", "\u0085"):
        s = s.replace(ch, f"\\u{ord(ch):04x}")
    return s


def render_markdown(
    info: dict, model: str, prompt: str, pages: Sequence[OcrPageResult], transcribed_at: str,
    source_pdf: str = "",
) -> str:
    fm = [
        ("notebook", info.get("notebook", "")),
        ("notebook_id", info.get("notebook_id", "")),
        ("folder", info.get("folder", "")),
        ("destination", info.get("destination", "")),
        ("pages", len(pages)),
        ("prompt", prompt),
        ("ocr_model", model),
        ("sent_at", info.get("sent_at", "")),
        ("transcribed_at", transcribed_at),
        ("source_pdf", source_pdf),
    ]
    head = "---\n" + "".join(f"{k}: {_scalar(v)}\n" for k, v in fm) + "---\n\n"
    body = "\n\n".join(
        f"<!-- PAGE {i} -->\n{lines_to_markdown(p.lines)}" for i, p in enumerate(pages, 1)
    )
    return head + body + "\n"


def process_notebook(
    root: Path,
    info_path: Path,
    cfg: RepoConfig,
    make_transcriber: TranscriberFactory,
    dpi: int = 200,
    now: datetime | None = None,
) -> NotebookOutcome:
    out = NotebookOutcome(info_path=info_path, notebook=info_path.name.removesuffix(INFO_SUFFIX))
    pdf_path, md_path, cache_path = sibling_paths(info_path)
    tmps = [Path(f"{p}.tmp-ocr") for p in (pdf_path, md_path, cache_path)]
    try:
        info_bytes = info_path.read_bytes()
        info = json.loads(info_bytes)
        if not isinstance(info, dict):
            raise ValueError(f"{info_path.name} must contain a JSON object")
        if isinstance(info.get("notebook"), str) and info["notebook"]:
            out.notebook = info["notebook"]
        if info.get("schema") != 1:
            raise ValueError(f"unsupported info schema {info.get('schema')!r} (expected 1)")
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF not found: {pdf_path.name}")

        prompt_name, prompt_text = resolve_prompt(cfg, info.get("prompt") or "")
        psha = prompt_sha256(prompt_text)
        rendered = render_pages(pdf_path, dpi=dpi)
        total = len(rendered)
        out.pages = total
        cache = load_cache(cache_path)
        plan = plan_pages(cache, [r.sha256 for r in rendered], cfg.model, psha)

        pdf_bytes = pdf_path.read_bytes()
        already_ours = cache is not None and _sha(pdf_bytes) == cache.output_pdf_sha256
        if already_ours and any(h is None for h in plan):
            raise RuntimeError(
                "PDF already carries a text layer; re-send the notebook from Grimoire to re-OCR it"
            )

        transcribe: PageTranscriber | None = None
        results: list[OcrPageResult] = []
        entries: list[PageEntry] = []
        for i, (rp, hit) in enumerate(zip(rendered, plan), 1):
            if hit is not None:
                print(f"page {i}/{total}: cached", flush=True)
                out.cached_pages.append(i)
                results.append(OcrPageResult(lines=hit.lines, raw_text=lines_to_markdown(hit.lines)))
                entries.append(hit)
            else:
                print(f"page {i}/{total}: OCR", flush=True)
                if transcribe is None:
                    transcribe = make_transcriber(cfg.model, prompt_text)
                res = transcribe(rp.png, "image/png", i, total)
                out.ocr_pages.append(i)
                results.append(res)
                entries.append(PageEntry(image_sha256=rp.sha256, lines=list(res.lines)))

        if already_ours:
            assert cache is not None
            out_pdf_sha = cache.output_pdf_sha256  # already carries our layer
            write_pdf = False
        else:
            embed_text_layer(pdf_path, results, output_path=tmps[0])
            out_pdf_sha = _sha(tmps[0].read_bytes())
            write_pdf = True

        stamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        tmps[1].write_text(
            render_markdown(info, cfg.model, prompt_name, results, stamp, source_pdf=pdf_path.name),
            encoding="utf-8",
        )
        save_cache(
            tmps[2],
            OcrCache(
                info_sha256=_sha(info_bytes),
                output_pdf_sha256=out_pdf_sha,
                model=cfg.model,
                prompt=prompt_name,
                prompt_sha256=psha,
                dpi=dpi,
                pages=entries,
            ),
        )
        if write_pdf:
            os.replace(tmps[0], pdf_path)
        os.replace(tmps[1], md_path)
        os.replace(tmps[2], cache_path)
        out.changed = [pdf_path, md_path, cache_path]
    except Exception as e:  # noqa: BLE001 - reported per notebook
        out.error = str(e) or type(e).__name__
        out.changed = []
    finally:
        for t in tmps:
            t.unlink(missing_ok=True)
    return out
