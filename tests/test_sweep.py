import numpy as np
import pytest
from pyinstrument import Profiler
from shapely.geometry import Point, Polygon

import trimesh
from trimesh.creation import _sweep_frames, sweep_polygon

trimesh.tol.strict = True


def arc_2d(final_angle, d=1, start_angle=0, splits=20):
    xs = np.linspace(start_angle, final_angle, splits)
    return np.stack((d / 2 * np.cos(xs), d / 2 * np.sin(xs)), axis=1)


def _roll(normal, edge):
    """Signed roll between corresponding edges after removing the bend."""
    # Independently transport each edge with Rodrigues' rotation formula.
    dot = trimesh.util.diagonal_dot
    axis = np.cross(normal[:-1], normal[1:])
    # At a half turn about the tracked edge, that edge stays fixed.
    # The unit-axis form avoids division by 1 + cos(pi).
    sine = np.linalg.norm(axis, axis=1)
    cosine = dot(normal[:-1], normal[1:])
    axis = trimesh.util.unitize(axis)
    cross = np.cross(axis, edge[:-1])
    moved = edge[:-1] + sine[:, None] * cross
    moved += (1.0 - cosine)[:, None] * np.cross(axis, cross)
    return np.arctan2(dot(np.cross(moved, edge[1:]), normal[1:]), dot(moved, edge[1:]))


def test_sweep_2448():
    theta = np.linspace(0, 2 * np.pi, 5, endpoint=False)
    polygon = Polygon(0.1 * np.column_stack((np.cos(theta), np.sin(theta))))
    path = np.array(
        [
            [-0.4844, 0.541, 0.0815],
            [-0.6675, 0.811, 0.4648],
            [-0.5557, 0.9077, 0.627],
            [-0.3574, 0.977, 0.723],
            [-0.1116, 1.001, 0.7],
            [0.1598, 0.973, 0.5425],
            [0.2084, 0.676, 0.1472],
        ]
    )
    mesh = sweep_polygon(polygon, path, cap=True, connect=False)
    assert mesh.is_volume and mesh.is_winding_consistent
    rings = mesh.vertices.reshape((-1, 5, 3))
    assert np.allclose(rings.mean(axis=1), path)
    offset = rings - path[:, None]
    assert np.allclose(np.linalg.norm(offset, axis=2), 0.1)

    segment = np.diff(path, axis=0)
    direction = np.pad(trimesh.util.unitize(segment), ((1, 1), (0, 0)), mode="edge")
    normal = trimesh.util.unitize(direction[:-1] + direction[1:])
    assert np.allclose(offset @ normal[:, :, None], 0.0)
    # The old sweep rolled over 40 degrees despite being a valid volume.
    assert np.allclose(_roll(normal, rings[:, 1] - rings[:, 0]), 0.0)
    # Approximate each strip by its height projected onto the two end normals.
    height = (segment * (normal[:-1] + normal[1:])).sum() / 2
    assert np.isclose(mesh.volume, polygon.area * height, rtol=1e-3)


@pytest.mark.parametrize("sign", [1, -1])
def test_sweep_poles(sign):
    # On a planar arch the component perpendicular to the plane stays fixed,
    # including where the slice normal passes exactly through either pole.
    theta = np.linspace(-np.pi / 2, np.pi / 2, 41)
    path = np.column_stack((np.cos(theta), np.zeros(len(theta)), sign * np.sin(theta)))
    mesh = sweep_polygon(Polygon([(-0.1, 0), (0.1, 0), (0, 0.05)]), path)
    assert mesh.is_volume
    y = mesh.vertices[:, 1].reshape((-1, 3))
    assert np.allclose(y, y[0])


@pytest.mark.parametrize("sign", [1, -1])
def test_sweep_near_poles(sign):
    # A thin helix makes the azimuth turn 1024 times while the normals
    # barely move. Accumulating that azimuth used to lose roll precision.
    i = np.arange(4097)
    theta = i * np.pi / 2
    for r in (0.0, 0.5 * trimesh.tol.merge, 1.05 * trimesh.tol.merge, 1e-6):
        path = np.column_stack((r * np.cos(theta), r * np.sin(theta), sign * i))
        axes = _sweep_frames(path, None, False)
        d = trimesh.util.unitize(np.diff(path, axis=0))
        normal = trimesh.util.unitize(np.vstack((d[0], d[:-1] + d[1:], d[-1])))
        offset = np.linalg.norm(normal[1:-1, :2], axis=1)
        assert np.max(np.abs(offset - r)) < 1e-15
        assert np.max(np.abs(axes @ axes.swapaxes(1, 2) - np.eye(2))) < 1e-14
        assert np.max(np.abs(_roll(normal, axes[:, 0]))) < 1e-13


def test_sweep_initial_frame():
    for direction, x, y in (
        ([0, 0, 1], [1, 0, 0], [0, 1, 0]),
        ([0, 0, -1], [1, 0, 0], [0, -1, 0]),
        ([1, 0, 0], [0, -1, 0], [0, 0, -1]),
    ):
        axes = _sweep_frames(np.array([[0.0, 0, 0], direction]), None, False)
        assert np.array_equal(axes[0], [x, y])

    # The seam lies in the polar region but the initial azimuth is defined.
    path = np.array([[0.0, 0, 0], [1, 1, 4], [0, 2, 0], [-1, 1, -4], [0, 0, 0]])
    axes = _sweep_frames(path, None, True)
    assert np.allclose(axes[0, 0], [0, -1, 0])
    assert np.max(np.abs(axes[0] - axes[-1])) < 1e-14


def test_sweep_antiparallel():
    # Both bisectors would have a positive Z component in exact arithmetic.
    # In float64 sqrt(1 + e**2) rounds to 1, leaving exactly +X and -X.
    e = 2.0**-28
    path = np.array([[-1 - e, -1, 1], [-e, 0, 1], [0, 0, 0], [0, 0, 4], [-e, 0, 3]])
    d = trimesh.util.unitize(np.diff(path, axis=0))
    assert np.all(np.linalg.norm(np.cross(d[:-1], d[1:]), axis=1) > 0)
    normal = trimesh.util.unitize(np.vstack((d[0], d[:-1] + d[1:], d[-1])))
    assert np.array_equal(normal[2], -normal[3])

    axes = _sweep_frames(path, None, False)
    # The incoming X axis has already rolled away from the reference -Y.
    assert abs(axes[2, 0, 2]) > 0.1
    assert np.max(np.abs(_roll(normal, axes[:, 0]))) < 1e-13
    assert np.allclose(axes[3], axes[2] * [[1], [-1]])
    frames = np.concatenate((axes, normal[:, None]), axis=1)
    assert np.max(np.abs(frames @ frames.swapaxes(1, 2) - np.eye(3))) < 1e-14
    assert np.max(np.abs(np.linalg.det(frames) - 1.0)) < 1e-14
    polygon = Polygon(0.01 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]))
    mesh = sweep_polygon(polygon, path)
    assert mesh.is_volume and mesh.is_winding_consistent and mesh.volume > 0


@pytest.mark.parametrize("connect", [False, True])
def test_sweep_trefoil(connect):
    # Nonzero holonomy and unequal segment lengths exercise the closing strip.
    t = np.linspace(0, 2 * np.pi, 121)
    r = 3 + np.cos(3 * t)
    path = np.column_stack((r * np.cos(2 * t), r * np.sin(2 * t), np.sin(3 * t)))
    polygon = Polygon([(-0.1, -0.05), (0.1, -0.05), (0.1, 0.05), (-0.1, 0.05)])
    segment = np.diff(path, axis=0)
    length = np.linalg.norm(segment, axis=1)
    direction = np.pad(
        trimesh.util.unitize(segment),
        ((1, 1), (0, 0)),
        mode="wrap" if connect else "edge",
    )
    normal = trimesh.util.unitize(direction[:-1] + direction[1:])
    angles = 0.3 * np.sin(t)
    mesh = sweep_polygon(polygon, path, connect=connect, angles=angles)
    assert mesh.is_volume and mesh.body_count == 1
    rings = mesh.vertices.reshape((-1, 4, 3))
    if connect:
        rings = np.concatenate((rings, rings[:1]))
    assert np.allclose(rings.mean(axis=1), path)
    roll = _roll(normal, rings[:, 1] - rings[:, 0]) + np.diff(angles)
    if connect:
        assert 0.1 < abs(roll.sum()) <= np.pi
        assert np.allclose(roll / length, roll.sum() / length.sum())
    else:
        assert np.allclose(roll, 0.0)


def test_sweep_hole():
    polygon = Polygon(
        [(-2, -1), (2, -1), (2, 1), (-2, 1)],
        holes=[[(-1, -0.5), (-1, 0.5), (1, 0.5), (1, -0.5)]],
    )
    for end in ([0, 0, -5], [1e-10, 0, -5], [1, 2, 3], [0, 0, 5]):
        mesh = sweep_polygon(polygon, [[0, 0, 0], end])
        assert mesh.is_volume and mesh.euler_number == 0
        assert np.isclose(mesh.volume, polygon.area * np.linalg.norm(end))
        if end == [0, 0, 5]:
            extruded = trimesh.creation.extrude_polygon(polygon, height=5)
            assert np.array_equal(mesh.vertices, extruded.vertices)

    path = [[0, 0, 0], [0, 0, 2], [0, 0, 5]]
    open_mesh = sweep_polygon(polygon, path, cap=False, angles=[0, np.pi / 4, np.pi / 2])
    assert not open_mesh.is_watertight
    rings = open_mesh.vertices.reshape((3, -1, 3))
    assert np.allclose(rings[-1, :, :2], rings[0, :, 1::-1] * [1, -1])

    t = np.linspace(0, 2 * np.pi, 61)
    loop = np.column_stack((10 * np.cos(t), 10 * np.sin(t), np.zeros(len(t))))
    tube = sweep_polygon(polygon, loop, cap=False)
    assert tube.is_volume and tube.body_count == 2


@pytest.mark.parametrize("engine", [k for k, ok in trimesh.creation._engines if ok])
@pytest.mark.parametrize("winding", [1, -1])
def test_sweep_winding(engine, winding):
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    loop = [[5, 0, 0], [0, 5, 0], [-5, 0, 0], [0, -5, 0], [5, 0, 0]]
    for holes in ([], [square * 0.5], [square[::-1] * 0.5]):
        polygon = Polygon(square[::winding], holes=holes)
        for sign in (-1, 1):
            path = [[0, 0, 0], [0, 0, 3 * sign]]
            mesh = sweep_polygon(polygon, path, engine=engine)
            assert mesh.is_volume and mesh.is_winding_consistent
            assert np.isclose(mesh.volume, 3 * polygon.area)
            tube = sweep_polygon(polygon, loop[::sign], cap=False, engine=engine)
            assert tube.is_volume and tube.is_winding_consistent
            assert tube.volume > 0 and tube.body_count == 1 + len(holes)


@pytest.mark.parametrize("step", [1, 2])
def test_sweep_cap_indices(monkeypatch, step):
    # A triangulated square with an off-center Steiner point, a redundant
    # closing vertex, and either all or alternating triangles reversed.
    polygon = Polygon([(-1, -1), (1, -1), (1, 1), (-1, 1)])
    vertices = np.vstack((polygon.exterior.coords, [0.25, 0.5]))
    faces = np.array([[0, 1, 5], [1, 2, 5], [2, 3, 5], [3, 0, 5]])
    faces[::step] = faces[::step, ::-1]
    monkeypatch.setattr(
        trimesh.creation, "triangulate_polygon", lambda polygon: (vertices, faces)
    )
    path = [[1, 2, 3], [1, 2, 4], [1, 2, 6]]
    mesh = sweep_polygon(polygon, path)
    assert mesh.is_volume and mesh.is_winding_consistent
    assert np.isclose(mesh.volume, 3 * polygon.area)
    assert len(mesh.vertices) == 4 * len(path) + 2
    assert mesh.referenced_vertices.all()
    assert np.allclose(mesh.vertices[-2:], [[1.25, 2.5, 3], [1.25, 2.5, 6]])

    # The two cap planes and their in-plane axes need not be the same.
    bent = sweep_polygon(polygon, [[0, 0, 0], [0, 0, 4], [4, 0, 4]])
    assert np.allclose(bent.vertices[-2:], [[0.25, 0.5, 0], [4, 0.5, 3.75]])


def test_sweep_steiner():
    pytest.importorskip("triangle")
    square = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    polygon = Polygon(square, holes=[square * 0.5])
    options = {"engine": "triangle", "triangle_args": "pq30a0.01"}
    vertices, _ = trimesh.creation.triangulate_polygon(polygon, **options)
    interior = sum(polygon.contains(Point(v)) for v in vertices)
    boundary = len(vertices) - interior
    assert interior > 1 and boundary > 8

    path = np.array([[1, 2, 3], [2, 4, 5], [4, 8, 9], [5, 10, 11]])
    mesh = sweep_polygon(polygon, path, **options)
    assert mesh.is_volume and mesh.is_winding_consistent
    assert np.isclose(mesh.volume, 12 * polygon.area)
    assert len(mesh.vertices) == boundary * len(path) + 2 * interior
    assert mesh.referenced_vertices.all()
    uncapped = sweep_polygon(polygon, path, cap=False, **options)
    assert len(uncapped.vertices) == boundary * len(path)
    assert uncapped.referenced_vertices.all()
    loop = [[5, 0, 0], [0, 5, 0], [-5, 0, 0], [0, -5, 0], [5, 0, 0]]
    tube = sweep_polygon(polygon, loop, **options)
    assert tube.is_volume and len(tube.vertices) == boundary * (len(loop) - 1)
    assert tube.referenced_vertices.all()


def test_sweep_degenerate():
    polygon = Point(0, 0).buffer(0.1)
    origin = [0, 0, 0]
    for path in (
        [origin],
        [origin, origin, [1, 0, 0]],
        [origin, [1e-10, 0, 0], [1, 0, 0]],
        [origin, [2, 0, 0], [1, 0, 0]],
        [origin, [2, 0, 0], [1, 1, 0], [1, 0, 0], origin],
    ):
        with pytest.raises(ValueError, match="Path"):
            sweep_polygon(polygon, path)


def test_simple_closed(h1=1, w=2, r=4.4):
    # a simple closed path
    square = Polygon([(-0.01, -h1 / 2), (w, -h1 / 2), (w, +h1 / 2), (-0.01, +h1 / 2)])
    circle = Point([0, 0]).buffer(1.0)

    # a simple square of side `r`
    path = [[0, 0, 0], [r, 0, 0], [r, r, 0], [0, r, 0], [0, 0, 0]]

    a = sweep_polygon(square, path)
    assert a.is_volume

    aa = sweep_polygon(square, path, connect=False)
    assert aa.is_volume

    # should have the same bounds but no longer a volume
    aaa = sweep_polygon(square, path, connect=False, cap=False)
    assert np.allclose(aa.bounds, aaa.bounds)
    assert not aaa.is_volume

    b = sweep_polygon(circle, path)
    assert b.is_volume


def test_simple_extrude(height=10):
    # make sure sweep behaves okay on a simple single segment path
    # this should be identical to the extrude operation
    circle = Point([0, 0]).buffer(1.0)

    # a simple extrusion
    path = [[0, 0, 0], [0, 0, height]]
    # will be running asserts inside function
    b = sweep_polygon(circle, path)

    # should be a straight extrude along Z
    expected = np.append(np.ptp(np.reshape(circle.bounds, (2, 2)), axis=0), height)
    assert np.allclose(expected, b.extents)

    # should be well constructed
    assert b.is_volume
    # volume should correspond to expected cylinder area
    assert np.isclose(b.volume, circle.area * height)


def test_simple_open():
    circle = Point([0, 0]).buffer(1.0)
    theta = np.linspace(0.0, np.pi, 100)
    path = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(len(theta))]) * 10

    a = sweep_polygon(circle, path)
    assert a.is_volume


def test_spline_3D():
    circle = Point([0, 0]).buffer(1.0)
    # make a 3D noodle using spline smoothing
    path = trimesh.path.simplify.resample_spline(
        [[0, 0, 0], [4, 4, 0], [5, 5, 0], [10, 0, 10], [0, 20, 0]], smooth=0.25, count=100
    )

    a = sweep_polygon(circle, path)
    assert a.is_volume
    assert a.body_count == 1


def test_screw():
    h = 200
    d = 8
    h1 = 1
    w = 2
    d = d - w
    h2 = h1

    lead = 2
    splits_per_turn = 4 * 20
    polygon = np.array([(-0.01, -h1 / 2), (w, -h2 / 2), (w, +h2 / 2), (-0.01, +h1 / 2)])
    h_ = h + h1
    n = int(np.ceil(splits_per_turn * h_ / lead))
    turns = n / splits_per_turn
    xys = arc_2d(2 * np.pi * turns, d, splits=n)
    zs = np.linspace(0, h_, n)[:, None]
    spin_path = np.concatenate((xys, zs), axis=1)

    with Profiler() as P:
        x = sweep_polygon(Polygon(polygon), spin_path)
    P.print()

    assert x.is_volume
    # The default frame should not roll, even after 100 turns.
    normal = trimesh.util.unitize(np.gradient(spin_path, axis=0))
    rings = x.vertices.reshape((n, 4, 3))
    assert np.allclose(_roll(normal, rings[:, 1] - rings[:, 0]), 0.0)

    # A screw thread needs extra roll to keep its profile pointing radially out.
    radial = np.cross(normal, [0, 0, 1])
    angles = np.r_[0.0, -_roll(normal, radial).cumsum()]
    thread = sweep_polygon(Polygon(polygon), spin_path, angles=angles)
    assert np.allclose(thread.extents[:2], d + w * 2, atol=0.01)
    assert np.allclose(thread.extents[2], h + h1 * 2, atol=0.01)

    # check without capping: should be the same size just without caps
    o = sweep_polygon(Polygon(polygon), spin_path, cap=False, connect=False)
    assert np.allclose(x.bounds, o.bounds)
    assert not o.is_volume

    # try spinning along an angle
    sweep_polygon(
        Polygon(polygon), spin_path, angles=np.linspace(0.0, np.pi / 2, len(spin_path))
    )

    circle = Point([0, 0]).buffer(1.0)
    theta = np.linspace(0.0, np.pi, 100)
    path = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(len(theta))]) * 10

    a = sweep_polygon(circle, path)
    assert a.is_volume


if __name__ == "__main__":
    test_simple_closed()
    test_simple_extrude()
    test_simple_open()
    test_screw()
    test_spline_3D()
