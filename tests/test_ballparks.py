"""The ballparks of the site: shape against the published figures, and every one of them can be drawn (Node)."""
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_ballparks():
    r = subprocess.run(["node", str(Path(__file__).with_name("site_park_check.js"))], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
