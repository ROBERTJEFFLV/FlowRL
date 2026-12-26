"""Check the editor that start.sh serves against a successful browser walkthrough."""

import hashlib
import json
import re
from pathlib import Path

DIST = Path(__file__).resolve().parents[1] / "vendor/CodefyUI/frontend/dist"
RELEASE = Path(__file__).with_name("editor_release.json")


def verify_editor(result):
    entry = (DIST / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r'<script[^>]+src="([^"]+)"', entry)
    assert scripts == [result["bundle"]], "Restart the server and rerun tests/gui_gradients.py"
    assert result["mapped"] > 0 and result["restored_steps"] == 2
    assert result["readonly_version"] == 0
    for part in re.findall(r'"(/assets/[^"]+)"', entry):
        assert (DIST / part.lstrip("/")).is_file(), part
    digest = hashlib.sha256()
    for path in sorted(DIST.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(DIST).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def test_editor_release():
    data = json.loads(RELEASE.read_text())
    assert verify_editor(data) == data["dist_sha256"], "Recheck the complete production build"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Print release record from GUI result.json")
    parser.add_argument("result", type=Path)
    result = json.loads(parser.parse_args().result.read_text())
    result["dist_sha256"] = verify_editor(result)
    print(json.dumps(result, indent=2))
