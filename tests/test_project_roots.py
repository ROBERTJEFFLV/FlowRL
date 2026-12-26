"""Flat examples must not leak into projects or override the project registry."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_project_switch(tmp_path):
    snippet = """
from app.config import settings
from app.core.projects import flat_graphs_dir
import os
from pathlib import Path
data = Path(os.environ["CODEFYUI_FLAT_DATA_DIR"])
assert settings.GRAPHS_DIR == data / "graphs" == flat_graphs_dir()
project = data / "test"
settings.derive_project_roots(project)
assert settings.GRAPHS_DIR == project / "graphs"
assert settings.LAYOUT_DIR == project / "layout"
assert settings.IMAGES_DIR == project / "assets/images"
assert settings.MODELS_DIR == project / "assets/models"
assert settings.MEDIA_DIR == project / "assets/media"
settings.derive_project_roots(None)
assert settings.GRAPHS_DIR == data / "graphs"
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("CODEFYUI_")}
    env.update(
        PYTHONPATH=str(ROOT / "vendor/CodefyUI/backend"),
        CODEFYUI_FLAT_DATA_DIR=str(tmp_path),
    )
    subprocess.run([sys.executable, "-c", snippet], env=env, check=True)
