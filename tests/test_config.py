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


def test_config_empty_model_and_bad_shapes(tmp_path):
    for yml in [
        "model: ''\ndefault_prompt: strict\nprompts:\n  strict: .grimoire/prompts/strict.md\n",
        "- a\n- b\n",
        "model: m\ndefault_prompt: strict\nprompts: [x]\n",
        "model: m\ndefault_prompt: strict\nprompts:\n  strict: .grimoire/prompts/missing.md\n",
    ]:
        with pytest.raises(ConfigError):
            load_repo_config(make_repo(tmp_path / str(abs(hash(yml))), yml))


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
