import hashlib

import pytest

from grimoire_ocr.config import ConfigError, load_repo_config, prompt_sha256, resolve_prompt
from grimoire_ocr.ocr import USER_PROMPT_TEMPLATE


def make_repo(tmp_path, yml=None, prompts=("strict", "clean")):
    g = tmp_path / ".grimoire"
    (g / "prompts").mkdir(parents=True)
    for p in prompts:
        (g / "prompts" / f"{p}.md").write_text(f"{p} text\n", encoding="utf-8")
    if yml is None:
        yml = (
            "model: gemini-x\ndefault_prompt: strict\nprompts:\n"
            "  strict: .grimoire/prompts/strict.md\n  clean: .grimoire/prompts/clean.md\n"
        )
    (g / "ocr.yml").write_text(yml, encoding="utf-8")
    return tmp_path


def test_config_ok(tmp_path):
    cfg = load_repo_config(make_repo(tmp_path))
    assert cfg.model == "gemini-x"
    assert cfg.default_prompt == "strict"
    assert cfg.prompts["clean"] == tmp_path / ".grimoire/prompts/clean.md"


def test_config_missing_file(tmp_path):
    with pytest.raises(ConfigError):
        load_repo_config(tmp_path)


def test_config_default_not_in_prompts(tmp_path):
    root = make_repo(
        tmp_path,
        "model: m\ndefault_prompt: nope\nprompts:\n  strict: .grimoire/prompts/strict.md\n",
    )
    with pytest.raises(ConfigError):
        load_repo_config(root)


BAD_YML = [
    "model: ''\ndefault_prompt: strict\nprompts:\n  strict: .grimoire/prompts/strict.md\n",
    "model: [m]\ndefault_prompt: strict\nprompts:\n  strict: .grimoire/prompts/strict.md\n",
    "- a\n- b\n",
    "model: m\ndefault_prompt: strict\nprompts: [x]\n",
    "model: m\ndefault_prompt: strict\nprompts:\n  strict: .grimoire/prompts/missing.md\n",
    "model: m\ndefault_prompt: [strict]\nprompts:\n  strict: .grimoire/prompts/strict.md\n",
    "model: m\ndefault_prompt: {a: b}\nprompts:\n  strict: .grimoire/prompts/strict.md\n",
]


@pytest.mark.parametrize("yml", BAD_YML, ids=range(len(BAD_YML)))
def test_config_bad_shapes_raise_config_error(tmp_path, yml):
    with pytest.raises(ConfigError):
        load_repo_config(make_repo(tmp_path, yml))


def test_resolve_prompt_unreadable_file(tmp_path):
    cfg = load_repo_config(make_repo(tmp_path))
    cfg.prompts["strict"].write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(ConfigError):
        resolve_prompt(cfg, "strict")
    cfg.prompts["strict"].unlink()
    with pytest.raises(ConfigError):
        resolve_prompt(cfg, "strict")


def test_resolve_default_and_unknown(tmp_path):
    cfg = load_repo_config(make_repo(tmp_path))
    assert resolve_prompt(cfg, "") == ("strict", "strict text\n")
    assert resolve_prompt(cfg, "clean") == ("clean", "clean text\n")
    with pytest.raises(ConfigError) as e:
        resolve_prompt(cfg, "wild")
    assert "strict" in str(e.value) and "clean" in str(e.value)


def test_prompt_sha256():
    expected = hashlib.sha256(("abc\n" + "\n--\n" + USER_PROMPT_TEMPLATE).encode("utf-8")).hexdigest()
    assert prompt_sha256("abc\n") == expected
