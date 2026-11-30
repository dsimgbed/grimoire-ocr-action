import json

import pytest

from grimoire_ocr.cache import OcrCache, PageEntry, load_cache, plan_pages, save_cache
from grimoire_ocr.ocr import OcrLine


def entry(sha):
    return PageEntry(image_sha256=sha, lines=[OcrLine(f"t-{sha}", (1, 2, 3, 4)), OcrLine("nobox")])


def make(shas, model="m", psha="p"):
    return OcrCache("i", "o", model, "strict", psha, 150, [entry(s) for s in shas])


def test_cache_roundtrip(tmp_path):
    c = make(["a", "b"])
    p = tmp_path / "c.json"
    save_cache(p, c)
    assert p.read_text(encoding="utf-8").endswith("\n")
    assert load_cache(p) == c


def test_cache_corrupt_is_none(tmp_path):
    p = tmp_path / "c.json"
    assert load_cache(p) is None
    p.write_text("{nope", encoding="utf-8")
    assert load_cache(p) is None
    p.write_text('{"schema": 2}', encoding="utf-8")
    assert load_cache(p) is None


def test_plan_reuses_matching_pages():
    c = make(["a", "b", "c"])
    assert plan_pages(c, ["a", "x", "c"], "m", "p") == [c.pages[0], None, c.pages[2]]


def test_plan_handles_reorder_and_insert():
    c = make(["a", "b"])
    assert plan_pages(c, ["b", "a", "new"], "m", "p") == [c.pages[1], c.pages[0], None]


def test_plan_prompt_or_model_change_forces_full():
    c = make(["a", "b"])
    assert plan_pages(c, ["a", "b"], "other", "p") == [None, None]
    assert plan_pages(c, ["a", "b"], "m", "q") == [None, None]
    assert plan_pages(None, ["a"], "m", "p") == [None]


def _good():
    return {
        "schema": 1, "info_sha256": "i", "output_pdf_sha256": "o", "model": "m",
        "prompt": "strict", "prompt_sha256": "p", "dpi": 150,
        "pages": [{"page": 1, "image_sha256": "a", "lines": [{"text": "t", "box_2d": [1, 2, 3, 4]}]}],
    }


def _mut(f):
    d = _good()
    f(d)
    return d


BAD = [
    _mut(lambda d: d["pages"][0].update(image_sha256=["a"])),
    _mut(lambda d: d["pages"][0]["lines"][0].update(box_2d="abcd")),
    _mut(lambda d: d["pages"][0]["lines"][0].update(box_2d=[1, 2, 3])),
    _mut(lambda d: d["pages"][0]["lines"][0].update(box_2d=[1, 2, 3, "x"])),
    _mut(lambda d: d["pages"][0]["lines"][0].update(text=5)),
    _mut(lambda d: d["pages"][0].update(lines="x")),
    _mut(lambda d: d.update(pages="x")),
    _mut(lambda d: d.update(dpi="150")),
    _mut(lambda d: d.update(model=1)),
    _mut(lambda d: d.update(prompt=None)),
    _mut(lambda d: d.update(prompt_sha256=[])),
    _mut(lambda d: d.update(info_sha256=1)),
    _mut(lambda d: d.update(output_pdf_sha256=1)),
]


@pytest.mark.parametrize("data", BAD, ids=range(len(BAD)))
def test_cache_wrong_field_types_is_none(tmp_path, data):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    assert load_cache(p) is None


def test_cache_good_fixture_loads(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(_good()), encoding="utf-8")
    assert load_cache(p) is not None


def test_plan_duplicate_image_sha_reuses_entry_twice():
    c = make(["a", "a"])
    plan = plan_pages(c, ["a", "a"], "m", "p")
    assert plan == [c.pages[0], c.pages[0]]
    assert plan_pages(c, ["a", "z", "a"], "m", "p") == [c.pages[0], None, c.pages[0]]
