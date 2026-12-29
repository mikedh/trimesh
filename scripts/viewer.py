"""
Build `scripts/frontend/viewer` into the single HTML file that
`trimesh.viewer.notebook` embeds scenes into. Needs `node`:

  python scripts/viewer.py
"""

import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "scripts" / "frontend"
TARGET = ROOT / "trimesh" / "resources" / "templates" / "viewer.zip"


def main() -> None:
    """
    Build the viewer with parcel and pack it into `viewer.zip`.
    """
    subprocess.check_call(["npm", "ci"], cwd=FRONTEND)
    subprocess.check_call(["npm", "run", "viewer"], cwd=FRONTEND)
    # one file means everything was inlined and nothing is loaded from a URL
    (page,) = (FRONTEND / "dist" / "viewer").iterdir()
    html = page.read_text()
    # python replaces this with the scene
    assert html.count("$B64GLTF") == 1
    # the default `ZipInfo` date is fixed so identical builds are identical files
    info = zipfile.ZipInfo("viewer.html.template")
    with zipfile.ZipFile(TARGET, "w") as archive:
        archive.writestr(info, html, zipfile.ZIP_DEFLATED, compresslevel=9)
    print(f"{TARGET.relative_to(ROOT)}: {TARGET.stat().st_size} bytes")


if __name__ == "__main__":
    main()
