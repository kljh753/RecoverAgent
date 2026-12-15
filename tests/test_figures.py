"""The paper figures must regenerate offline from the public checkout."""

import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_readme_figures_are_current_and_self_contained():
    subprocess.run([sys.executable, "-S", "-m", "scripts.figures", "--check"], cwd=ROOT, check=True)
    readme = (ROOT / "README.md").read_text("utf-8")
    images = re.findall(r"!\[[^\]]+\]\((assets/figures/[^)]+\.svg)\)", readme)
    assert {"recovery-training.svg", "training-groups.svg", "challenge-results.svg",
            "phase5-development.svg", "phase6-results.svg", "phase7-results.svg"} <= {
        Path(name).name for name in images}
    assert "../assets/figures/phase6-fork.svg" in (ROOT / "docs/phase6.md").read_text("utf-8")
    images.append("assets/figures/phase6-fork.svg")
    for image in images:
        root = ET.parse(ROOT / image).getroot()
        assert root.findtext("{*}title") and root.findtext("{*}desc")
        assert root.get("viewBox")
        for element in root.iter():
            assert element.tag.split("}")[-1] not in {"script", "image", "foreignObject"}
            assert not any(key.endswith("href") for key in element.attrib)
