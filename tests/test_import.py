"""
test_import.py
-------------------

Make sure trimesh is importing right.
"""

import platform
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


class ImportTests(unittest.TestCase):
    def test_path(self):
        import os

        # make sure trimesh imports without any environment variables
        # this was failing on `PATH` at some point
        keys = list(os.environ.keys())
        path = {k: os.environ.pop(k) for k in keys}

        # this should succeed with nothing in PATH
        import trimesh

        # not sure if this is necessary but put back removed values
        for key, value in path.items():
            os.environ[key] = value

        # do a very basic operation
        assert trimesh.creation.icosphere().is_volume

        # searching `PATH` for executables takes seconds on Windows
        # so importing trimesh should never call `shutil.which`
        code = "import shutil; shutil.which = None; import trimesh"
        subprocess.check_call([sys.executable, "-c", code])

        # directories matching the current platform's patterns
        # should be searched after `PATH` in reverse sorted order
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ):
            for name in ["Blender 4.2", "Blender 3.6", "other"]:
                os.makedirs(os.path.join(root, name))
            # patterns may use environment variables like `%ProgramFiles%`
            os.environ["TRIMESH_SEARCH_ROOT"] = root
            pattern = (os.path.join("${TRIMESH_SEARCH_ROOT}", "*Blender*"),)
            names = ["windows", "darwin", "linux"]
            search = trimesh.interfaces.blender.SearchPath(
                **dict.fromkeys(names, pattern)
            )
            expected = [os.path.join(root, f"Blender {v}") for v in ["4.2", "3.6"]]
            entries = [p for p in os.environ["PATH"].split(os.pathsep) if len(p) > 0]
            assert str(search).split(os.pathsep) == entries + expected
            # patterns for other platforms are not searched
            names.remove(platform.system().lower())
            other = trimesh.interfaces.blender.SearchPath(**dict.fromkeys(names, pattern))
            assert str(other).split(os.pathsep) == entries


if __name__ == "__main__":
    unittest.main()
