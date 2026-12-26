import re

import numpy as np

from ..geometry import triangulate_quads
from ..util import array_to_string, comment_strip, decode_text


def load_off(file_obj, **kwargs) -> dict:
    """
    Load an OFF file into the kwargs for a Trimesh constructor.

    Parameters
    ----------
    file_obj : file object
      Contains an OFF file

    Returns
    ----------
    loaded : dict
      kwargs for Trimesh constructor
    """
    text = file_obj.read()
    # will magically survive weird encoding sometimes
    # comment strip will handle all cases of commenting
    text = comment_strip(decode_text(text)).strip()

    # split the first key
    _, header, raw = re.split("(COFF|OFF)", text, maxsplit=1)
    if header.upper() not in ["OFF", "COFF"]:
        raise NameError(f"Not an OFF file! Header was: `{header}`")

    # split into lines and remove whitespace
    splits = [i.strip() for i in str.splitlines(str(raw))]
    # remove empty lines
    splits = [i for i in splits if len(i) > 0]

    # the first non-comment line should be the counts
    if not splits:
        raise ValueError("OFF file is missing the vertex/face count line")
    counts = np.array(splits[0].split(), dtype=np.int64)
    if counts.size < 2:
        raise ValueError("OFF file has a malformed vertex/face count line")
    vertex_count, face_count = counts[:2]

    rows = [i.split() for i in splits[1 : vertex_count + 1]]
    vertices = np.array([i[:3] for i in rows], dtype=np.float64)

    # will fail if incorrect number of vertices loaded
    vertices = vertices.reshape((vertex_count, 3))

    # COFF stores a color after each vertex position: RGB or RGBA,
    # as floats in the range 0.0-1.0 or integers in the range 0-255
    vertex_colors = None
    if header.upper() == "COFF" and rows and len(rows[0]) >= 6:
        vertex_colors = _parse_colors([i[3:7] for i in rows])

    # get lines with face data
    lines = [i.split() for i in splits[vertex_count + 1 : vertex_count + face_count + 1]]
    # the first value is count, and a color may follow the indices
    faces = [line[1 : int(line[0]) + 1] for line in lines]
    face_colors = _parse_colors(
        [line[int(line[0]) + 1 : int(line[0]) + 5] for line in lines],
        integers=True,
    )

    if face_colors is not None:
        # triangulate_quads groups triangles, then quads, then polygons,
        # and each polygon becomes `len(face) - 2` triangles
        lengths = np.array([len(i) for i in faces], dtype=np.int64)
        order = np.concatenate(
            [np.nonzero(lengths == n)[0] for n in (3, 4)]
            + [np.nonzero(lengths > 4)[0]]
        )
        face_colors = np.repeat(face_colors[order], lengths[order] - 2, axis=0)

    faces = triangulate_quads(faces)
    # faces must reference vertices that actually exist, otherwise the mesh
    # blows up later with a cryptic IndexError and a negative index silently
    # wraps into a wrong face
    if len(faces) and (faces.min() < 0 or faces.max() >= vertex_count):
        raise ValueError("OFF file has a face index outside the range of its vertices")

    # save data as kwargs for a trimesh.Trimesh
    kwargs = {"vertices": vertices, "faces": faces}
    if vertex_colors is not None:
        kwargs["vertex_colors"] = vertex_colors
    if face_colors is not None:
        kwargs["face_colors"] = face_colors

    return kwargs


def _parse_colors(rows, integers=False):
    """
    Parse RGB or RGBA color rows into floats in the range 0.0-1.0.

    Returns None unless every row has 3 or 4 values, so a missing
    color or a single colormap index is left unsupported rather
    than guessed at. Face colors written as integers are in the
    range 0-255, while decimals are in the range 0.0-1.0.
    """
    if not rows or any(len(row) not in (3, 4) for row in rows):
        return None
    colors = np.array(rows, dtype=np.float64)
    decimal = any(
        "." in token or "e" in token.lower() for row in rows for token in row
    )
    if colors.max() > 1.0 or (integers and not decimal):
        colors = colors / 255.0
    return colors


def export_off(mesh, digits=10) -> str:
    """
    Export a mesh as an OFF file, a simple text format

    Parameters
    -----------
    mesh : trimesh.Trimesh
      Geometry to export
    digits : int
      Number of digits to include on floats

    Returns
    -----------
    export : str
      OFF format output
    """
    # make sure specified digits is an int
    digits = int(digits)
    # prepend a 3 (face count) to each face
    faces_stacked = np.column_stack((np.ones(len(mesh.faces)) * 3, mesh.faces)).astype(
        np.int64
    )
    # the header is vertex count, face count, another number
    export = "\n".join(
        [
            "OFF",
            str(len(mesh.vertices)) + " " + str(len(mesh.faces)) + " 0",
            array_to_string(mesh.vertices, col_delim=" ", row_delim="\n", digits=digits),
            array_to_string(faces_stacked, col_delim=" ", row_delim="\n"),
            "",
        ]
    )

    return export


_off_loaders = {"off": load_off}
_off_exporters = {"off": export_off}
