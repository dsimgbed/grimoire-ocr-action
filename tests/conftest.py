from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
import pytest

from grimoire_ocr.ocr import OcrLine, OcrPageResult, render_pages


def _draw_pdf(path: Path, labels: list[str]) -> None:
    doc = pymupdf.open()
    for label in labels:
        page = doc.new_page(width=400, height=560)
        h = hashlib.sha256(label.encode()).digest()
        for i in range(6):  # filled shapes only, never text objects
            x = 20 + h[i * 3] % 280
            y = 20 + h[i * 3 + 1] % 420
            size = 20 + h[i * 3 + 2] % 80
            if i % 2:
                page.draw_circle(pymupdf.Point(x, y), size / 2, fill=(0, 0, 0))
            else:
                page.draw_rect(pymupdf.Rect(x, y, x + size, y + size), fill=(0, 0, 0))
    doc.save(str(path))
    doc.close()


@dataclass
class Stub:
    labels: dict[str, str] = field(default_factory=dict)  # png sha -> page label
    calls: list[tuple[str, str, int]] = field(default_factory=list)
    fail_on_page: int | None = None

    def factory(self, model: str, system_prompt: str):
        def transcribe(png: bytes, mime: str, page_num: int, total: int) -> OcrPageResult:
            self.calls.append((model, system_prompt, page_num))
            if self.fail_on_page == page_num:
                raise RuntimeError(f"boom on page {page_num}")
            label = self.labels.get(hashlib.sha256(png).hexdigest(), "?")
            line = OcrLine(text=f"page {label}", box_2d=(100, 100, 200, 900))
            return OcrPageResult(lines=[line], raw_text=f"page {label}")

        return transcribe

    @property
    def pages_called(self) -> list[int]:
        return [c[2] for c in self.calls]


@pytest.fixture
def stub() -> Stub:
    return Stub()


@pytest.fixture
def stub_factory(stub):
    return stub.factory


@pytest.fixture
def make_notebook(stub):
    def _make(
        root: Path,
        rel: str = "sub/nb",
        pages: list[str] | None = None,
        prompt: str = "strict",
        ocr: bool = True,
        sent_at: str = "2026-11-30T10:00:00Z",
    ) -> Path:
        pages = ["A", "B", "C"] if pages is None else pages
        pdf = root / f"{rel}.pdf"
        pdf.parent.mkdir(parents=True, exist_ok=True)
        _draw_pdf(pdf, pages)
        for label, rp in zip(pages, render_pages(pdf)):
            stub.labels[hashlib.sha256(rp.png).hexdigest()] = label
        info = {
            "schema": 1,
            "notebook": "My Notebook",
            "notebook_id": "nb-123",
            "folder": "Work",
            "destination": "owner/repo",
            "pages": len(pages),
            "prompt": prompt,
            "ocr": ocr,
            "sent_at": sent_at,
        }
        info_path = root / f"{rel}.grimoire.json"
        info_path.write_text(json.dumps(info), encoding="utf-8")
        return info_path

    return _make


@pytest.fixture
def consumer_root(tmp_path: Path) -> Path:
    (tmp_path / ".grimoire").mkdir()
    (tmp_path / ".grimoire" / "strict.md").write_text("STRICT PROMPT", encoding="utf-8")
    (tmp_path / ".grimoire" / "clean.md").write_text("CLEAN PROMPT", encoding="utf-8")
    (tmp_path / ".grimoire" / "ocr.yml").write_text(
        "model: stub-model\ndefault_prompt: strict\nprompts:\n"
        "  strict: .grimoire/strict.md\n  clean: .grimoire/clean.md\n",
        encoding="utf-8",
    )
    return tmp_path
