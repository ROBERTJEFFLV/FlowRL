"""Compatibility of optional Simplified Chinese curriculum text with version 1 paths."""

import json

import pytest

paths = pytest.importorskip("app.core.learning_paths", reason="requires the optional CodefyUI runtime")


def curriculum(text):
    return {
        "version": 1,
        "paths": [
            {
                "id": "flight",
                "level": "beginner",
                "title": text,
                "summary": text,
                "lessons": [
                    {
                        "id": "start",
                        "example": "FlowRL/flight",
                        "title": text,
                        "objectives": [text, text],
                        "try": [text, text],
                        "check": [{"q": text, "a": text}],
                        "requires": [],
                    }
                ],
            }
        ],
    }


@pytest.mark.parametrize("extra", [{}, {"zh-CN": "训练策略"}])
def test_legacy_and_simplified_chinese_round_trip(tmp_path, extra):
    raw = curriculum({"en": "Train a policy", "zh-TW": "訓練策略", **extra})
    file = tmp_path / "learning_paths.json"
    file.write_text(json.dumps(raw), encoding="utf-8")
    assert paths.load_learning_paths(file) == raw["paths"]


@pytest.mark.parametrize("key", ["en", "zh-TW", "zh-CN", "zh_CN"])
@pytest.mark.parametrize("bad", [None, "", " \t\u3000", "字" * 601])
def test_reject_invalid_explicit_answers(key, bad):
    raw = curriculum({"en": "Train", "zh-TW": "訓練"})
    check = raw["paths"][0]["lessons"][0]["check"][0]
    check["a"] = {**check["a"], key: bad}
    with pytest.raises(paths.ValidationError) as exc:
        paths.parse_learning_paths(raw)
    assert exc.value.errors()[0]["loc"] == ("paths", 0, "lessons", 0, "check", 0, "a", key)


def test_shipped_curriculum_includes_simplified_copy_for_every_learning_step():
    from pathlib import Path

    file = Path(__file__).resolve().parents[1] / "vendor/CodefyUI/examples/learning_paths.json"
    data = paths.load_learning_paths(file)
    assert len(data) >= 4

    def check(item):
        if isinstance(item, dict):
            if "zh-TW" in item:
                assert item["zh-CN"].strip()
            for child in item.values():
                check(child)
        if isinstance(item, list):
            for child in item:
                check(child)

    check(data)
