from pathlib import Path

import pymupdf

from grimoire_ocr.ocr import (
    OcrLine,
    OcrPageResult,
    embed_text_layer,
    lines_to_markdown,
    parse_ocr_response,
    render_pages,
)


def test_parse_valid_boxes():
    res = parse_ocr_response('[{"box_2d": [10, 20, 30, 400], "text": "hello"}]')
    assert res.lines == [OcrLine("hello", (10, 20, 30, 400))]
    assert res.raw_text == "hello"


def test_parse_drops_out_of_range_box():
    res = parse_ocr_response('[{"box_2d": [0, 0, 1001, 5], "text": "kept"}]')
    assert res.lines == [OcrLine("kept", None)]


def test_parse_non_json_falls_back_to_text():
    res = parse_ocr_response("just plain text")
    assert res.lines == [OcrLine("just plain text")]
    assert res.raw_text == "just plain text"


def test_markdown_paragraph_gap():
    lines = [
        OcrLine("a", (0, 0, 10, 100)),
        OcrLine("b", (12, 0, 22, 100)),
        OcrLine("c", (100, 0, 110, 100)),
    ]
    assert lines_to_markdown(lines) == "a\nb\n\nc"


def _blank_pdf(path: Path, rect: bool = False) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    if rect:
        page.draw_rect(pymupdf.Rect(50, 50, 150, 150), fill=(0, 0, 0))
    doc.save(str(path))
    doc.close()
    return path


def test_text_layer_searchable_and_struck_stripped(tmp_path):
    pdf = _blank_pdf(tmp_path / "h.pdf")
    lines = [
        OcrLine("Climate [struck: bad] governance needs accountability.", (120, 100, 160, 820)),
        OcrLine("Structural depth matters.", (200, 100, 240, 520)),
    ]
    res = OcrPageResult(lines, "\n".join(l.text for l in lines))
    out = embed_text_layer(pdf, [res])
    assert out == pdf
    with pymupdf.open(str(out)) as doc:
        page = doc[0]
        gov = page.search_for("governance")
        depth = page.search_for("Structural depth")
        assert len(gov) == 1 and len(depth) == 1
        assert gov[0].y0 < depth[0].y0
        assert gov[0].y1 < depth[0].y0 + 10
        assert page.search_for("struck") == []


def test_embed_to_separate_output(tmp_path):
    pdf = _blank_pdf(tmp_path / "h.pdf")
    out = tmp_path / "o.pdf"
    embed_text_layer(pdf, [OcrPageResult([OcrLine("hello", (100, 100, 140, 400))], "hello")], out)
    with pymupdf.open(str(out)) as doc:
        assert len(doc[0].search_for("hello")) == 1
    with pymupdf.open(str(pdf)) as doc:
        assert doc[0].search_for("hello") == []


def test_render_hash_stable(tmp_path):
    a = _blank_pdf(tmp_path / "a.pdf")
    b = _blank_pdf(tmp_path / "b.pdf", rect=True)
    r1, r2 = render_pages(a), render_pages(a)
    assert len(r1) == 1 and r1[0].png[:4] == b"\x89PNG"
    assert r1[0].sha256 == r2[0].sha256
    assert render_pages(b)[0].sha256 != r1[0].sha256


# --- Gemini transient error retries -------------------------------------------------------

import pytest  # noqa: E402
from google.genai import errors as genai_errors  # noqa: E402

from grimoire_ocr.ocr import gemini_transcriber  # noqa: E402


class _Resp:
    text = '[{"box_2d": [10, 20, 30, 400], "text": "ok"}]'


class _FakeClient:
    def __init__(self, failures):
        self.failures = list(failures)
        self.calls = 0
        self.models = self

    def generate_content(self, **kwargs):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return _Resp()


def _api(code: int) -> genai_errors.APIError:
    return genai_errors.APIError(code, {"error": {"message": "x", "status": "S"}})


def test_gemini_retries_transient_then_succeeds():
    client = _FakeClient([_api(429), ConnectionError("reset")])
    slept: list[float] = []
    t = gemini_transcriber("k", "m", "p", client=client, sleep=slept.append)
    assert t(b"png", "image/png", 1, 1).raw_text == "ok"
    assert client.calls == 3
    assert slept == [2, 6]


@pytest.mark.parametrize("code", [500, 503])
def test_gemini_retries_server_errors(code):
    client = _FakeClient([_api(code)])
    slept: list[float] = []
    t = gemini_transcriber("k", "m", "p", client=client, sleep=slept.append)
    assert t(b"png", "image/png", 1, 1).raw_text == "ok"
    assert slept == [2]


def test_gemini_gives_up_after_three_attempts():
    client = _FakeClient([_api(503), _api(503), _api(503), _api(503)])
    slept: list[float] = []
    t = gemini_transcriber("k", "m", "p", client=client, sleep=slept.append)
    with pytest.raises(genai_errors.APIError):
        t(b"png", "image/png", 1, 1)
    assert client.calls == 3
    assert slept == [2, 6]


def test_gemini_does_not_retry_permanent_errors():
    client = _FakeClient([_api(400)])
    slept: list[float] = []
    t = gemini_transcriber("k", "m", "p", client=client, sleep=slept.append)
    with pytest.raises(genai_errors.APIError):
        t(b"png", "image/png", 1, 1)
    assert client.calls == 1 and slept == []
