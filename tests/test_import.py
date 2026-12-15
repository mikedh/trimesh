"""
test_import.py
-------------------

Make sure trimesh is importing right.
"""

import subprocess
import sys
import unittest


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

    def test_which_on_demand(self):
        # searching `PATH` can take seconds on Windows so importing
        # trimesh shouldn't look for `blender` or `binvox`: #2478
        code = """
import shutil
calls = []
which = shutil.which
shutil.which = lambda cmd, **kwargs: calls.append(cmd) or which(cmd, **kwargs)

import trimesh

# only `drc` registration still needs to search on import
assert set(calls) <= {"draco_encoder", "draco_decoder"}, calls
assert trimesh.exchange.binvox.binvox_encoder == which("binvox")
engines = trimesh.boolean.engines_available
assert ("blender" in engines) == trimesh.interfaces.blender.exists
assert calls.count("blender") == 1, calls
"""
        subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    unittest.main()
