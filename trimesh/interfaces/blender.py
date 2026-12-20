import glob
import os
import platform

from .. import util
from ..constants import log
from ..resources import get_string
from ..typed import Any, BooleanOperationType, Floating, Iterable
from .generic import MeshScript

# found on first use by `__getattr__` rather than on import
exists: bool
_blender_executable: str | None

# blender is often installed outside of `PATH` on Windows and Mac
# so also search directories matching these patterns by platform
_blender_patterns = {
    "windows": (
        r"%ProgramFiles%\Blender Foundation\*Blender*",
        r"%ProgramFiles(x86)%\Blender Foundation\*Blender*",
    ),
    "darwin": (
        "/Applications/[Bb]lender*.app/Contents/MacOS",
        "/Applications/Blender/[Bb]lender*.app/Contents/MacOS",
        "~/Applications/[Bb]lender*.app/Contents/MacOS",
    ),
}


def __getattr__(name: str) -> Any:
    """
    Search for `blender` when `exists` or `_blender_executable` is first
    used rather than on import as searching `PATH` is slow on Windows.
    """
    # also called directly so return values already stored on the module
    if name in globals():
        return globals()[name]
    if name not in ("exists", "_blender_executable"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # `PATH` then matching directories with the newest version first
    paths = os.environ.get("PATH", "").split(os.pathsep) + [
        path
        for pattern in _blender_patterns.get(platform.system().lower(), ())
        for path in sorted(
            glob.glob(os.path.expandvars(os.path.expanduser(pattern))), reverse=True
        )
    ]
    search = os.pathsep.join(p for p in paths if len(p) > 0)
    log.debug("searching for blender in: %s", search)
    executable = util.which("blender", path=search)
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
    executable = __getattr__("_blender_executable")
    if executable is None:
        raise ValueError(
            "No boolean backend: `pip install manifold3d` or install `blender`"
        )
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
        blend.replacement["BLENDER"] = executable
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
    executable = __getattr__("_blender_executable")
    if executable is None:
        raise ValueError("No blender available!")

    # get the template from our resources folder
    template = get_string("templates/blender_unwrap.py.template")
    script = template.replace("$ANGLE_LIMIT", f"{angle_limit:.6f}").replace(
        "$ISLAND_MARGIN", f"{island_margin:.6f}"
    )

    with MeshScript(meshes=[mesh], script=script, exchange="obj", debug=debug) as blend:
        # substitute so a path with spaces stays one argument
        blend.replacement["BLENDER"] = executable
        result = blend.run("$BLENDER --background --python $SCRIPT")

    for m in util.make_sequence(result):
        # blender returns actively incorrect face normals
        m.face_normals = None

    return result
