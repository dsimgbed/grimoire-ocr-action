from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import pymupdf

from grimoire_ocr.config import load_repo_config
from grimoire_ocr.process import find_pending, process_notebook, render_markdown, sibling_paths
from grimoire_ocr.ocr import OcrLine, OcrPageResult


def run(root, info, stub, **kw):
    cfg = load_repo_config(root)
    return process_notebook(root, info, cfg, stub.factory, **kw)


def hits(pdf, text):
    with pymupdf.open(str(pdf)) as d:
        return [len(p.search_for(text)) for p in d]


def test_sibling_paths(tmp_path):
    p = tmp_path / "a" / "X.grimoire.json"
    assert sibling_paths(p) == (tmp_path / "a" / "X.pdf", tmp_path / "a" / "X.md", tmp_path / "a" / "X.ocr.json")


def test_first_run_ocrs_all_pages(consumer_root, make_notebook, stub):
    info = make_notebook(consumer_root)
    assert find_pending(consumer_root) == [info]
    out = run(consumer_root, info, stub)
    assert out.error is None
    assert out.pages == 3 and out.ocr_pages == [1, 2, 3] and out.cached_pages == []
    assert out.notebook == "My Notebook"
    assert stub.pages_called == [1, 2, 3]
    pdf, md, oj = sibling_paths(info)
    assert out.changed == [pdf, md, oj]
    text = md.read_text()
    assert text.count("<!-- PAGE") == 3
    assert "pages: 3" in text
    cache = json.loads(oj.read_text())
    assert len(cache["pages"]) == 3
    assert cache["pages"][0]["lines"][0]["box_2d"] == [100, 100, 200, 900]
    assert hits(pdf, "page") == [1, 1, 1]
    assert find_pending(consumer_root) == []


def test_resend_same_pages_reuses_cache(consumer_root, make_notebook, stub):
    info = make_notebook(consumer_root)
    run(consumer_root, info, stub)
    stub.calls.clear()
    make_notebook(consumer_root, sent_at="2026-12-01T10:00:00Z")
    assert find_pending(consumer_root) == [info]
    out = run(consumer_root, info, stub)
    assert out.error is None and out.cached_pages == [1, 2, 3] and out.ocr_pages == []
    assert stub.calls == []
    assert hits(sibling_paths(info)[0], "page") == [1, 1, 1]


def test_changed_page_only_reocrs_that_page(consumer_root, make_notebook, stub):
    info = make_notebook(consumer_root)
    run(consumer_root, info, stub)
    stub.calls.clear()
    make_notebook(consumer_root, pages=["A", "B2", "C"])
    out = run(consumer_root, info, stub)
    assert stub.pages_called == [2]
    assert out.ocr_pages == [2] and out.cached_pages == [1, 3]


def test_added_and_removed_pages(consumer_root, make_notebook, stub):
    info = make_notebook(consumer_root)
    run(consumer_root, info, stub)
    stub.calls.clear()
    make_notebook(consumer_root, pages=["A", "B", "C", "D"])
    run(consumer_root, info, stub)
    assert stub.pages_called == [4]
    stub.calls.clear()
    make_notebook(consumer_root, pages=["A", "B"])
    out = run(consumer_root, info, stub)
    assert stub.calls == [] and out.error is None
    pdf, md, oj = sibling_paths(info)
    assert len(json.loads(oj.read_text())["pages"]) == 2
    assert md.read_text().count("<!-- PAGE") == 2


def test_prompt_change_forces_full(consumer_root, make_notebook, stub):
    info = make_notebook(consumer_root)
    run(consumer_root, info, stub)
    stub.calls.clear()
    (consumer_root / ".grimoire" / "strict.md").write_text("DIFFERENT")
    make_notebook(consumer_root)  # re-send: fresh PDF without our layer
    run(consumer_root, info, stub)
    assert stub.pages_called == [1, 2, 3]


def test_model_change_forces_full(consumer_root, make_notebook, stub):
    info = make_notebook(consumer_root)
    run(consumer_root, info, stub)
    stub.calls.clear()
    yml = consumer_root / ".grimoire" / "ocr.yml"
    yml.write_text(yml.read_text().replace("stub-model", "other-model"))
    make_notebook(consumer_root)  # re-send: fresh PDF without our layer
    run(consumer_root, info, stub)
    assert stub.pages_called == [1, 2, 3]
    assert {c[0] for c in stub.calls} == {"other-model"}


def test_named_prompt_used(consumer_root, make_notebook, stub):
    info = make_notebook(consumer_root, prompt="clean")
    run(consumer_root, info, stub)
    assert {c[1] for c in stub.calls} == {"CLEAN PROMPT"}
    stub.calls.clear()
    info = make_notebook(consumer_root, rel="other", prompt="")
    run(consumer_root, info, stub)
    assert {c[1] for c in stub.calls} == {"STRICT PROMPT"}


def test_ocr_false_not_pending(consumer_root, make_notebook):
    make_notebook(consumer_root, ocr=False)
    assert find_pending(consumer_root) == []


def test_missing_ocr_key_is_pending_and_git_ignored(consumer_root, make_notebook):
    info = make_notebook(consumer_root)
    d = json.loads(info.read_text())
    del d["ocr"]
    info.write_text(json.dumps(d))
    make_notebook(consumer_root, rel=".git/x")
    assert find_pending(consumer_root) == [info]


def test_transcriber_failure_changes_nothing(consumer_root, make_notebook, stub):
    info = make_notebook(consumer_root)
    run(consumer_root, info, stub)
    pdf, md, oj = sibling_paths(info)
    before = (pdf.read_bytes(), md.read_bytes(), oj.read_bytes())
    make_notebook(consumer_root, pages=["X", "Y", "Z"])
    new_pdf = pdf.read_bytes()
    stub.fail_on_page = 2
    out = run(consumer_root, info, stub)
    assert out.error and "boom" in out.error and out.changed == []
    assert pdf.read_bytes() == new_pdf != before[0]
    assert (md.read_bytes(), oj.read_bytes()) == before[1:]
    assert not list(pdf.parent.glob("*tmp*"))


def test_no_double_layer(consumer_root, make_notebook, stub):
    info = make_notebook(consumer_root)
    run(consumer_root, info, stub)
    stub.calls.clear()
    d = json.loads(info.read_text())
    d["sent_at"] = "2026-12-01T00:00:00Z"
    info.write_text(json.dumps(d))
    assert find_pending(consumer_root) == [info]
    out = run(consumer_root, info, stub)
    assert out.error is None and stub.calls == []
    assert hits(sibling_paths(info)[0], "page A")[0] == 1
    assert find_pending(consumer_root) == []


def test_bad_info_file(consumer_root, make_notebook, stub):
    info = make_notebook(consumer_root)
    d = json.loads(info.read_text())
    d["schema"] = 2
    info.write_text(json.dumps(d))
    out = run(consumer_root, info, stub)
    assert out.error and out.changed == []
    assert not sibling_paths(info)[1].exists() and not sibling_paths(info)[2].exists()
    info.write_text("not json{")
    assert find_pending(consumer_root) == [info]
    out = run(consumer_root, info, stub)
    assert out.error and out.notebook == "nb"
    assert not sibling_paths(info)[2].exists()


def test_missing_pdf(consumer_root, make_notebook, stub):
    info = make_notebook(consumer_root)
    sibling_paths(info)[0].unlink()
    assert run(consumer_root, info, stub).error


def test_render_markdown_front_matter():
    info = {"notebook": 'A: "b"', "notebook_id": "id", "folder": "", "destination": "o/r", "sent_at": "2026-01-01T00:00:00Z", "prompt": "strict"}
    pages = [OcrPageResult(lines=[OcrLine("hi", None)], raw_text="hi")] * 2
    md = render_markdown(info, "m", "strict", pages, "2026-01-02T00:00:00Z")
    assert md.startswith("---\n") and md.endswith("\n")
    assert 'notebook: "A: \\"b\\""' in md
    assert 'folder: ""' in md
    assert "pages: 2\n" in md
    assert "<!-- PAGE 1 -->" in md and "<!-- PAGE 2 -->" in md


def test_now_used_for_transcribed_at(consumer_root, make_notebook, stub):
    info = make_notebook(consumer_root)
    run(consumer_root, info, stub, now=datetime(2026, 5, 6, 7, 8, 9, tzinfo=timezone.utc))
    assert 'transcribed_at: "2026-05-06T07:08:09Z"' in sibling_paths(info)[1].read_text()


def test_stale_layer_guard(consumer_root, make_notebook, stub):
    info = make_notebook(consumer_root)
    run(consumer_root, info, stub)
    stub.calls.clear()
    (consumer_root / ".grimoire" / "strict.md").write_text("CHANGED PROMPT")
    d = json.loads(info.read_text())
    d["sent_at"] = "2026-12-02T00:00:00Z"
    info.write_text(json.dumps(d))
    files = sibling_paths(info)
    before = [f.read_bytes() for f in files]
    out = run(consumer_root, info, stub)
    assert out.error == "PDF already carries a text layer; re-send the notebook from Grimoire to re-OCR it"
    assert out.changed == [] and stub.calls == []
    assert [f.read_bytes() for f in files] == before


def test_front_matter_is_valid_yaml():
    import yaml

    names = ["[Draft] notes", "- a", "*x", "@x", "%x", "null", "12", 'a: b "c" #d',
             "line\r\nbreak", "x y", "اردو نوٹس", "a b c\u0085d"]
    for name in names:
        md = render_markdown({"notebook": name}, "m", "p", [OcrPageResult([], "")], "2026-01-01T00:00:00Z")
        fm = md.split("---\n")[1]
        doc = yaml.safe_load(fm)
        assert doc["notebook"] == name, name
        assert doc["pages"] == 1


def test_progress_output(consumer_root, make_notebook, stub, capsys):
    info = make_notebook(consumer_root)
    run(consumer_root, info, stub)
    assert "page 1/3: OCR" in capsys.readouterr().out
    make_notebook(consumer_root, sent_at="2026-12-01T10:00:00Z")
    run(consumer_root, info, stub)
    assert "page 1/3: cached" in capsys.readouterr().out
