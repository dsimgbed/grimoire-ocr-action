"""Gemini Vision handwriting OCR core: page rendering, response parsing, invisible PDF text layer."""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

USER_PROMPT_TEMPLATE = (
    "Transcribe page {page_num} of {total_pages} as a JSON array of "
    "{{\"box_2d\": [ymin, xmin, ymax, xmax], \"text\": \"...\"}} lines in natural reading order. "
    "Tightly box the core height of each handwritten line. Follow the system instructions exactly."
)

_OCR_JSON_SCHEMA: dict[str, Any] = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}},
            "text": {"type": "STRING"},
        },
        "required": ["box_2d", "text"],
    },
}

_STRUCK_WRAPPER_RE = re.compile(r"\[struck\s*:\s*([^\]]*)\]", re.IGNORECASE)


@dataclass(frozen=True)
class OcrLine:
    text: str
    box_2d: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class OcrPageResult:
    lines: list[OcrLine]
    raw_text: str

PageTranscriber = Callable[[bytes, str, int, int], OcrPageResult]  # (png, mime, page_num, total)


@dataclass(frozen=True)
class RenderedPage:
    png: bytes
    sha256: str


def render_pages(pdf_path: Path, dpi: int = 200) -> list[RenderedPage]:
    """Render each PDF page to PNG plus a sha256 over its raw pixels (cache fingerprint)."""
    import pymupdf

    pages: list[RenderedPage] = []
    scale = dpi / 72.0
    matrix = pymupdf.Matrix(scale, scale)
    with pymupdf.open(str(pdf_path)) as doc:
        for page in doc:
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            digest = hashlib.sha256(f"{pix.width}x{pix.height}\n".encode() + pix.samples).hexdigest()
            pages.append(RenderedPage(png=pix.tobytes("png"), sha256=digest))
    return pages


def lines_to_markdown(lines: Sequence[OcrLine]) -> str:
    """Reconstruct readable verbatim markdown preserving paragraph gaps from vertical spacing."""
    if not lines:
        return ""
    valid_heights = [
        (ln.box_2d[2] - ln.box_2d[0])
        for ln in lines
        if ln.box_2d is not None and ln.box_2d[2] > ln.box_2d[0]
    ]
    median_h = statistics.median(valid_heights) if valid_heights else 0.0

    out: list[str] = []
    prev_ymax: int | None = None
    for ln in lines:
        text = ln.text.strip()
        if not text:
            continue
        if prev_ymax is not None and ln.box_2d is not None and median_h > 0:
            gap = ln.box_2d[0] - prev_ymax
            if gap > median_h * 0.9:
                out.append("")
        out.append(text)
        if ln.box_2d is not None:
            prev_ymax = ln.box_2d[2]
    return "\n".join(out).strip()



def parse_ocr_response(raw_json: str) -> OcrPageResult:
    try:
        parsed = json.loads(raw_json)
    except (ValueError, TypeError):
        clean = (raw_json or "").strip()
        return OcrPageResult(lines=[OcrLine(text=clean)] if clean else [], raw_text=clean)

    if not isinstance(parsed, list):
        clean = str(parsed).strip()
        return OcrPageResult(lines=[OcrLine(text=clean)] if clean else [], raw_text=clean)

    lines: list[OcrLine] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        raw_box = item.get("box_2d")
        box: tuple[int, int, int, int] | None = None
        if isinstance(raw_box, list) and len(raw_box) == 4:
            try:
                y0, x0, y1, x1 = (int(v) for v in raw_box)
                if 0 <= y0 < y1 <= 1000 and 0 <= x0 < x1 <= 1000:
                    box = (y0, x0, y1, x1)
            except (TypeError, ValueError):
                box = None
        lines.append(OcrLine(text=text, box_2d=box))

    return OcrPageResult(lines=lines, raw_text=lines_to_markdown(lines))



RETRY_DELAYS: tuple[float, ...] = (2.0, 6.0)  # waits between the 3 attempts per page
_TRANSIENT_HTTP = {429, 500, 503}


def _is_transient(exc: BaseException) -> bool:
    """Rate limits, server hiccups and dropped connections are worth another try."""
    try:
        from google.genai import errors as genai_errors
    except ImportError:  # pragma: no cover - google-genai is a hard requirement
        genai_errors = None
    if genai_errors is not None and isinstance(exc, genai_errors.APIError):
        return exc.code in _TRANSIENT_HTTP
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    # google-genai's transport (httpx / httpx2) raises TransportError subclasses for
    # connect/read failures and timeouts; match by name so we need not import it.
    return any(
        c.__name__ == "TransportError" and c.__module__.split(".")[0] in ("httpx", "httpx2")
        for c in type(exc).__mro__
    )


def gemini_transcriber(
    api_key: str,
    model: str,
    system_prompt: str,
    *,
    client: Any = None,
    sleep: Callable[[float], None] | None = None,
) -> PageTranscriber:
    import time

    from google.genai import types

    if client is None:
        from google import genai

        client = genai.Client(api_key=api_key)
    wait = time.sleep if sleep is None else sleep

    def _transcribe_page(img_bytes: bytes, mime_type: str, page_num: int, total_pages: int) -> OcrPageResult:
        prompt = USER_PROMPT_TEMPLATE.format(page_num=page_num, total_pages=total_pages)
        delays = list(RETRY_DELAYS)
        while True:
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=[
                        types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=_OCR_JSON_SCHEMA,
                    ),
                )
                break
            except Exception as e:
                if not delays or not _is_transient(e):
                    raise
                wait(delays.pop(0))
        return parse_ocr_response(response.text or "")

    return _transcribe_page


def _pdf_layer_text(line_text: str) -> str:
    """Strip `[struck: ...]` bracket markup in the PDF overlay so word positions stay aligned."""
    return _STRUCK_WRAPPER_RE.sub(lambda m: m.group(1).strip(), line_text).strip()


def embed_text_layer(
    pdf_path: Path,
    pages: Sequence[OcrPageResult],
    output_path: Path | None = None,
) -> Path:
    """Embed an invisible (`render_mode=3`) Ctrl+F text layer over raw handwritten PDF pages."""
    import pymupdf

    target = output_path or pdf_path
    tmp_path = target.with_suffix(".searchable.tmp.pdf")

    with pymupdf.open(str(pdf_path)) as doc:
        for idx, result in enumerate(pages):
            if idx >= len(doc):
                break
            page = doc[idx]
            pw, ph = float(page.rect.width), float(page.rect.height)

            box_heights = [
                ((ln.box_2d[2] - ln.box_2d[0]) / 1000.0) * ph
                for ln in result.lines
                if ln.box_2d is not None and ln.box_2d[2] > ln.box_2d[0]
            ]
            median_h = statistics.median(box_heights) if box_heights else 20.0

            placed_any_boxed = False
            for ln in result.lines:
                overlay_text = _pdf_layer_text(ln.text)
                if not overlay_text:
                    continue
                if ln.box_2d is None:
                    continue
                ymin, xmin, ymax, xmax = ln.box_2d
                x0 = (xmin / 1000.0) * pw
                y0 = (ymin / 1000.0) * ph
                x1 = (xmax / 1000.0) * pw
                y1 = (ymax / 1000.0) * ph

                box_h = max(6.0, y1 - y0)
                box_w = max(8.0, x1 - x0)

                # Clamp effective height to median line height so tall ascenders/descenders
                # don't inflate Ctrl+F highlights into adjacent handwritten lines.
                eff_h = min(box_h, median_h * 1.15)
                fontsize = max(6.0, min(eff_h * 0.52, 16.0))

                tw = pymupdf.get_text_length(overlay_text, fontname="helv", fontsize=fontsize)
                if tw <= 0:
                    continue

                scale_x = box_w / tw
                if scale_x < 0.45 or scale_x > 1.65:
                    # Re-scale fontsize modestly before clamping horizontal stretch
                    adjusted_fs = max(5.0, min(16.0, fontsize * max(0.55, min(1.35, scale_x))))
                    fontsize = adjusted_fs
                    tw = pymupdf.get_text_length(overlay_text, fontname="helv", fontsize=fontsize)
                    scale_x = max(0.45, min(1.65, box_w / tw)) if tw > 0 else 1.0

                # Place baseline near vertical middle-lower of the tight box so highlight
                # centers cleanly across the handwritten line rather than spilling downward.
                baseline_y = y0 + (box_h * 0.64)
                pt = pymupdf.Point(x0, baseline_y)
                morph = (pt, pymupdf.Matrix(scale_x, 1.0))
                page.insert_text(
                    pt,
                    overlay_text,
                    fontname="helv",
                    fontsize=fontsize,
                    render_mode=3,
                    morph=morph,
                )
                placed_any_boxed = True

            # Fallback for plain-text transcribers (no boxes): invisible page-level text block
            if not placed_any_boxed and result.raw_text.strip():
                fallback_text = _pdf_layer_text(result.raw_text)
                rect = pymupdf.Rect(24, 24, max(48, pw - 24), max(48, ph - 24))
                page.insert_textbox(rect, fallback_text, fontname="helv", fontsize=9.0, render_mode=3)

        doc.save(str(tmp_path), deflate=True)

    tmp_path.replace(target)
    return target
