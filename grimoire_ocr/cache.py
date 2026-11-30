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


def load_cache(path: Path) -> OcrCache | None:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(d, dict) or d.get("schema") != CACHE_SCHEMA:
            return None
        pages = [
            PageEntry(
                image_sha256=p["image_sha256"],
                lines=[
                    OcrLine(
                        text=ln["text"],
                        box_2d=tuple(ln["box_2d"]) if ln.get("box_2d") is not None else None,
                    )
                    for ln in p["lines"]
                ],
            )
            for p in d["pages"]
        ]
        return OcrCache(
            info_sha256=d["info_sha256"],
            output_pdf_sha256=d["output_pdf_sha256"],
            model=d["model"],
            prompt=d["prompt"],
            prompt_sha256=d["prompt_sha256"],
            dpi=int(d["dpi"]),
            pages=pages,
        )
    except (OSError, ValueError, KeyError, TypeError):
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
