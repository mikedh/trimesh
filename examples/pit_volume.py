"""
pit_volume.py
----------------

Mined volume between two surveys of an open pit, and its plan
sections per bench. All data here is synthetic.
"""

import numpy as np

import trimesh


def solid_above(x, y, z, datum):
    """Close a height grid into a watertight solid down to a flat datum."""
    rows, cols = z.shape
    top = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    base = top * [1, 1, 0] + [0, 0, datum]
    i = np.arange(rows * cols).reshape(rows, cols)
    a, b, c, d = (k.ravel() for k in (i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]))
    quads = np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    # the boundary of the grid, in order, to build the four walls
    ring = np.concatenate((i[0, :-1], i[:-1, -1], i[-1, :0:-1], i[:0:-1, 0]))
    nxt, off = np.roll(ring, -1), rows * cols
    walls = np.vstack(
        (
            np.column_stack((ring, ring + off, nxt + off)),
            np.column_stack((ring, nxt + off, nxt)),
        )
    )
    mesh = trimesh.Trimesh(
        np.vstack((top, base)), np.vstack((quads, quads[:, ::-1] + off, walls))
    )
    mesh.fix_normals()
    return mesh


if __name__ == "__main__":
    # two surveys on the same 5 m grid: the original ground
    # and the ground after mining a conical pit
    x, y = np.meshgrid(np.linspace(0, 400, 81), np.linspace(0, 400, 81))
    before = 100.0 + 0.02 * x
    depth = np.clip(150 - np.hypot(x - 200, y - 200), 0, None) * 0.8
    after = before - depth

    solid_before = solid_above(x, y, before, datum=-50.0)
    solid_after = solid_above(x, y, after, datum=-50.0)
    assert solid_before.is_watertight and solid_after.is_watertight

    # the mined rock is what the first solid has and the second does not
    mined = solid_before.difference(solid_after)
    print(f"mined volume: {mined.volume:,.0f} m3")

    # the same volume straight from the grids, as a check
    assert np.isclose(mined.volume, (before - after).sum() * 5.0**2)

    # plan section of the pit on each 10 m bench
    levels = np.arange(0.0, 110.0, 10.0)
    sections = mined.section_multiplane(
        plane_origin=[0, 0, 0], plane_normal=[0, 0, 1], heights=levels
    )
    for level, section in zip(levels, sections):
        if section is not None:
            print(f"bench {level:4.0f} m: {section.area:8,.0f} m2")
