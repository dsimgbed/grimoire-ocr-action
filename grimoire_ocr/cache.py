"""Per-page OCR cache so unchanged pages are not re-OCRed."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .ocr import OcrLine

CACHE_SCHEMA = 1


@dataclass
class PageEntry:
    image_sha256: str
    lines: list[OcrLine]


@dataclass
class OcrCache:
    info_sha256: str
    output_pdf_sha256: str
    model: str
    prompt: str
    prompt_sha256: str
    dpi: int
    pages: list[PageEntry]


def _is_box(b: object) -> bool:
    return b is None or (
        isinstance(b, list) and len(b) == 4 and all(type(v) is int for v in b)
    )


def load_cache(path: Path) -> OcrCache | None:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(d, dict) or d.get("schema") != CACHE_SCHEMA:
            return None
        for k in ("info_sha256", "output_pdf_sha256", "model", "prompt", "prompt_sha256"):
            if not isinstance(d[k], str):
                return None
        if type(d["dpi"]) is not int or not isinstance(d["pages"], list):
            return None
        pages = []
        for p in d["pages"]:
            if not isinstance(p["image_sha256"], str) or not isinstance(p["lines"], list):
                return None
            lines = []
            for ln in p["lines"]:
                if not isinstance(ln["text"], str) or not _is_box(ln.get("box_2d")):
                    return None
                box = ln.get("box_2d")
                lines.append(OcrLine(text=ln["text"], box_2d=tuple(box) if box is not None else None))
            pages.append(PageEntry(image_sha256=p["image_sha256"], lines=lines))
        return OcrCache(
            info_sha256=d["info_sha256"],
            output_pdf_sha256=d["output_pdf_sha256"],
            model=d["model"],
            prompt=d["prompt"],
            prompt_sha256=d["prompt_sha256"],
            dpi=d["dpi"],
            pages=pages,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def save_cache(path: Path, c: OcrCache) -> None:
    d = {
        "schema": CACHE_SCHEMA,
        "info_sha256": c.info_sha256,
        "output_pdf_sha256": c.output_pdf_sha256,
        "model": c.model,
        "prompt": c.prompt,
        "prompt_sha256": c.prompt_sha256,
        "dpi": c.dpi,
        "pages": [
            {
                "page": i + 1,
                "image_sha256": p.image_sha256,
                "lines": [
                    {"text": ln.text, "box_2d": list(ln.box_2d) if ln.box_2d is not None else None}
                    for ln in p.lines
                ],
            }
            for i, p in enumerate(c.pages)
        ],
    }
    Path(path).write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def plan_pages(
    c: OcrCache | None, image_shas: list[str], model: str, prompt_sha: str
) -> list[PageEntry | None]:
    if c is None or c.model != model or c.prompt_sha256 != prompt_sha:
        return [None] * len(image_shas)
    by_sha: dict[str, PageEntry] = {}
    for p in c.pages:
        by_sha.setdefault(p.image_sha256, p)
    return [by_sha.get(s) for s in image_shas]
