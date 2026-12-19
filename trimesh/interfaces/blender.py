import glob
import os
import platform
from dataclasses import dataclass

from .. import util
from ..constants import log
from ..resources import get_string
from ..typed import Any, BooleanOperationType, Floating, Iterable
from .generic import MeshScript

# found on first use by `__getattr__` rather than on import
exists: bool
_blender_executable: str | None


@dataclass
class SearchPath:
    """
    Glob patterns of directories to search for an executable in
    addition to `PATH` keyed by `platform.system().lower()`, which
    may contain `~` or environment variables like `%ProgramFiles%`.
    """

    windows: tuple[str, ...] = ()
    darwin: tuple[str, ...] = ()
    linux: tuple[str, ...] = ()

    def __str__(self) -> str:
        """
        Get `PATH` followed by directories matching this platform's
        patterns in reverse sorted order, as `shutil.which` expects.
        """
        patterns = getattr(self, platform.system().lower(), ())
        paths = os.environ.get("PATH", "").split(os.pathsep)
        paths.extend(
            path
            for pattern in patterns
            for path in sorted(
                glob.glob(os.path.expandvars(os.path.expanduser(pattern))), reverse=True
            )
        )
        return os.pathsep.join(p for p in paths if len(p) > 0)

    def which(self, name: str) -> str | None:
        """
        Find an executable by name in these directories.

        Parameters
        ------------
        name
          The name of the executable, i.e. `blender`

        Returns
        ----------
        path
          The full path to the executable or None if not found.
        """
        return util.which(name, path=str(self))


def __getattr__(name: str) -> Any:
    """
    Search for `blender` when `exists` or `_blender_executable` is first
    used rather than on import as searching `PATH` is slow on Windows.
    """
    if name in globals():
        return globals()[name]
    if name not in ("exists", "_blender_executable"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # blender is often installed outside of `PATH` on Windows and Mac
    search = SearchPath(
        windows=(
            r"%ProgramFiles%\Blender Foundation\*Blender*",
            r"%ProgramFiles(x86)%\Blender Foundation\*Blender*",
        ),
        darwin=(
            "/Applications/[Bb]lender*.app/Contents/MacOS",
            "/Applications/Blender/[Bb]lender*.app/Contents/MacOS",
            "~/Applications/[Bb]lender*.app/Contents/MacOS",
        ),
    )
    log.debug("searching for blender in: %s", search)
    executable = search.which("blender")
    # store on the module so the search only happens once
    globals().update(_blender_executable=executable, exists=executable is not None)
    return globals()[name]


# a map that translates:
# `trimesh.BooleanOperationType` -> blender value
_blender_bool = {
    "union": "UNION",
    "difference": "DIFFERENCE",
    "intersection": "INTERSECT",
}


def boolean(
    meshes: Iterable,
    operation: BooleanOperationType = "difference",
    use_exact: bool = True,
    use_self: bool = False,
    debug: bool = False,
    check_volume: bool = True,
):
    """
    Run a boolean operation with multiple meshes using Blender.

    Parameters
    -----------
    meshes
      List of mesh objects to be operated on
    operation
      Type of boolean operation ("difference", "union", "intersect").
    use_exact
      Use the "exact" mode as opposed to the "fast" mode.
    use_self
      Whether to consider self-intersections.
    debug
      Provide additional output for troubleshooting.
    check_volume
      Raise an error if not all meshes are watertight
      positive volumes. Advanced users may want to ignore
      this check as it is expensive.

    Returns
    ----------
    result
      The result of the boolean operation on the provided meshes.
    """
    if not __getattr__("exists"):
        raise ValueError("No blender available!")
    if check_volume and not all(m.is_volume for m in meshes):
        raise ValueError("Not all meshes are volumes!")

    # conversions from the trimesh `BooleanOperationType` to the blender option
    key = operation.lower().strip()
    if key not in _blender_bool:
        raise ValueError(
            f"`{operation}` is not a valid boolean: `{_blender_bool.keys()}`"
        )

    if use_exact:
        solver_options = "EXACT"
    else:
        solver_options = "FAST"

    # get the template from our resources folder
    template = get_string("templates/blender_boolean.py.tmpl")
    # use string substitutions rather than `string.Template` as we aren't going
    # to be filling in all the values here, `MeshScript` is going to be
    # the source of `$MESH_PRE`, etc.
    script = (
        template.replace("$OPERATION", _blender_bool[key])
        .replace("$SOLVER_OPTIONS", solver_options)
        .replace("$USE_SELF", f"{use_self}")
    )
    with MeshScript(meshes=meshes, script=script, debug=debug) as blend:
        # substitute so a path with spaces stays one argument
        blend.replacement["BLENDER"] = __getattr__("_blender_executable")
        result = blend.run("$BLENDER --background --python $SCRIPT")

    result = util.make_sequence(result)
    for m in result:
        # blender returns actively incorrect face normals
        m.face_normals = None

    return util.concatenate(result)


def unwrap(
    mesh,
    angle_limit: Floating = 66.0,
    island_margin: Floating = 0.0,
    debug: bool = False,
):
    """
    Run an unwrap operation using blender.
    """
    if not __getattr__("exists"):
        raise ValueError("No blender available!")

    # get the template from our resources folder
    template = get_string("templates/blender_unwrap.py.template")
    script = template.replace("$ANGLE_LIMIT", f"{angle_limit:.6f}").replace(
        "$ISLAND_MARGIN", f"{island_margin:.6f}"
    )

    with MeshScript(meshes=[mesh], script=script, exchange="obj", debug=debug) as blend:
        # substitute so a path with spaces stays one argument
        blend.replacement["BLENDER"] = __getattr__("_blender_executable")
        result = blend.run("$BLENDER --background --python $SCRIPT")

    for m in util.make_sequence(result):
        # blender returns actively incorrect face normals
        m.face_normals = None

    return result
