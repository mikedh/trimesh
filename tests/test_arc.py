try:
    from . import generic as g
except BaseException:
    import generic as g


@g.pytest.mark.parametrize("dimension", [2, 3])
@g.pytest.mark.parametrize("close", [False, True])
def test_discrete_endpoints(dimension, close):
    points = g.np.array([[2.0, 0.0], [0.0, 2.0], [-2.0, 0.0]])
    if dimension == 3:
        points = g.trimesh.transform_points(
            g.trimesh.util.stack_3D(points), next(g.random_transforms(1))
        )
    discrete = g.trimesh.path.arc.discretize_arc(points, close=close)
    assert discrete.shape[1] == dimension
    if close:
        assert g.np.array_equal(discrete[0], discrete[-1])
    else:
        assert g.np.array_equal(discrete[[0, -1]], points[[0, -1]])


def test_arclength():
    """
    Check our arc length against the discrete version
    """
    # make sure we actually check something
    checked = set()

    # loop through our 2D corpus
    for p in g.get_2D():
        for e in p.entities:
            # add the entity type
            checked.add(e.__class__.__name__)

            # discretize to an (n, 2) polyline
            d = e.discrete(vertices=p.vertices)
            if len(d) == 0:
                # didn't discretize, `Text` entities do this
                continue

            # get the length as a sum of line segment lengths
            d_l = g.np.linalg.norm(g.np.diff(d, axis=0), axis=1).sum()
            # get the reported length from the entity itself
            # this should be analytical for arcs, splines, etc
            e_l = e.length(vertices=p.vertices)

            # assert the two are within 0.1%
            assert g.np.isclose(d_l, e_l, rtol=0.001), f"{d_l} != {e_l}"

    # make sure we checked at least one arc and line
    assert "Arc" in checked
    assert "Line" in checked


def test_center():
    from trimesh.path.arc import arc_center

    test_points = [[[0, 0], [1.0, 1], [2, 0]]]
    test_results = [[[1, 0], 1.0]]
    points = test_points[0]
    res_center, res_radius = test_results[0]
    center_info = arc_center(points)
    C, R, _N, _angle = (
        center_info["center"],
        center_info["radius"],
        center_info["normal"],
        center_info["span"],
    )

    assert abs(R - res_radius) < g.tol_path.zero
    assert g.np.linalg.norm(C - res_center) < g.tol_path.zero
    # large magnitude arc failed some coplanar tests
    c = g.trimesh.path.arc.arc_center(
        [
            [30156.18, 1673.64, -2914.56],
            [30152.91, 1780.09, -2885.51],
            [30148.3, 1875.81, -2857.79],
        ]
    )
    assert len(c.center) == 3


def test_length():
    # open arcs are `radius * angle` and closed arcs the full circumference
    radius = 2.0
    for angle in [g.np.pi / 2, g.np.pi, g.np.pi * 1.5]:
        theta = g.np.array([0.0, angle / 2.0, angle])
        vertices = g.np.column_stack((g.np.cos(theta), g.np.sin(theta))) * radius
        arc = g.trimesh.path.entities.Arc([0, 1, 2])
        length = arc.length(vertices)
        assert g.np.isclose(length, radius * angle)
        # the discrete polyline is inscribed so it is slightly shorter
        chords = g.np.diff(arc.discrete(vertices), axis=0)
        polyline = g.np.linalg.norm(chords, axis=1).sum()
        assert polyline <= length and g.np.isclose(polyline, length, rtol=1e-3)

    circle = g.trimesh.path.creation.circle(radius=radius)
    assert g.np.isclose(circle.length, g.np.pi * 2.0 * radius)


def test_center_random():
    from trimesh.path.arc import arc_center

    # Test that arc centers work on well formed random points in 2D and 3D
    min_angle = g.np.radians(2)
    count = 1000

    center_3D = (g.random((count, 3)) - 0.5) * 50
    center_2D = center_3D[:, 0:2]
    radii = g.np.clip(g.random(count) * 100, min_angle, g.np.inf)

    angles = g.random((count, 2)) * (g.np.pi - min_angle) + min_angle
    angles = g.np.column_stack((g.np.zeros(count), g.np.cumsum(angles, axis=1)))

    points_2D = g.np.column_stack(
        (
            g.np.cos(angles[:, 0]),
            g.np.sin(angles[:, 0]),
            g.np.cos(angles[:, 1]),
            g.np.sin(angles[:, 1]),
            g.np.cos(angles[:, 2]),
            g.np.sin(angles[:, 2]),
        )
    ).reshape((-1, 6))
    points_2D *= radii.reshape((-1, 1))
    points_2D += g.np.tile(center_2D, (1, 3))
    points_2D = points_2D.reshape((-1, 3, 2))
    points_3D = g.np.column_stack(
        (
            points_2D.reshape((-1, 2)),
            g.np.tile(center_3D[:, 2].reshape((-1, 1)), (1, 3)).reshape(-1),
        )
    ).reshape((-1, 3, 3))
    for center, radius, three in zip(center_2D, radii, points_2D):
        info = arc_center(three)

        assert g.np.allclose(center, info["center"])
        assert g.np.allclose(radius, info["radius"])

    for center, radius, three, transform in zip(
        center_3D, radii, points_3D, g.random_transforms(len(radii), translate=0.0)
    ):
        center = g.trimesh.transformations.transform_points([center], transform)[0]
        three = g.trimesh.transformations.transform_points(three, transform)

        info = arc_center(three)

        assert g.np.allclose(center, info["center"])
        assert g.np.allclose(radius, info["radius"])


def test_span_exact():
    # integer points on an integer circle are exact inputs on every platform
    # so the span is exact for any sweep, direction, translation and scale,
    # including the half circle where an arccos loses half its digits
    from trimesh.path.arc import arc_center

    radius = 5**2 * 13 * 17 * 29
    x = g.np.arange(-radius, radius + 1)
    y = g.np.sqrt(radius**2 - x**2)
    half = g.np.column_stack((x, y))[(y > 0) & (y == g.np.round(y))]
    # every point has its antipode at `index + len(half)`
    lattice = g.np.vstack((half, -half))
    theta = g.np.arctan2(*lattice.T[::-1])
    random = g.np.random.default_rng(5)
    count = len(lattice)
    # three distinct lattice points per arc
    general = g.np.argsort(random.random((750, count)), axis=1)[:, :3]
    # a start, its antipode, and any other point as the middle
    first = random.integers(count, size=250)
    step = random.choice(g.np.delete(g.np.arange(1, count), len(half) - 1), 250)
    antipodal = g.np.column_stack((first, first + step, first + len(half))) % count
    for index in g.np.vstack((general, antipodal)):
        index = index[g.np.argsort(theta[index])]
        offset = random.integers(-3000, 3001, 2) * radius
        three = (lattice[index] + offset) * 2.0 ** random.integers(-20, 4)
        span = arc_center(three[:: random.choice([-1, 1])]).span
        assert abs(span - (theta[index[2]] - theta[index[0]])) < g.tol.zero


def test_bounds_exact():
    # the bounds of a 2D or 3D arc in either direction are exact: every point
    # of a dense sampling of the true arc lies inside them, and each side is
    # touched within that sampling's own chord error
    from trimesh.path.entities import Arc

    random = g.np.random.default_rng(3)
    samples = 100000
    for dimension, tilt, kind in [
        (2, 0.0, g.trimesh.path.Path2D),
        (3, g.np.pi, g.trimesh.path.Path3D),
    ]:
        three = []
        for _ in range(200):
            radius = random.uniform(0.01, 100.0)
            start = random.uniform(-g.np.pi * 2.0, g.np.pi * 2.0)
            sweep = random.choice([-1.0, 1.0]) * random.uniform(0.05, g.np.pi * 1.99)
            dense = start + sweep * g.np.linspace(0.0, 1.0, samples)
            circle = g.np.column_stack(
                (g.np.cos(dense), g.np.sin(dense), g.np.zeros(samples))
            )
            # tilt about a random in-plane axis which leaves 2D arcs in plane
            matrix = g.trimesh.transformations.rotation_matrix(
                random.uniform(0.0, tilt), [*random.uniform(-1.0, 1.0, 2), 0.0]
            )
            truth = radius * circle @ matrix[:3, :3].T + random.uniform(-50.0, 50.0, 3)
            truth = truth[:, :dimension]
            three.append(truth[[0, samples // 3, -1]])
            bounds = Arc(points=[0, 1, 2]).bounds(three[-1])
            chord = radius * (1.0 - g.np.cos(abs(sweep) / samples / 2.0))
            margin = g.tol.merge * radius
            assert (truth >= bounds[0] - margin).all()
            assert (truth <= bounds[1] + margin).all()
            assert g.np.allclose(
                bounds, [truth.min(axis=0), truth.max(axis=0)], atol=chord + margin
            )
        # vectorized path bounds match the union of every arc's exact bounds
        entities = [Arc(points=[i, i + 1, i + 2]) for i in range(0, 600, 3)]
        vertices = g.np.vstack(three)
        each = g.np.vstack([e.bounds(vertices) for e in entities])
        path = kind(entities=entities, vertices=vertices)
        assert g.np.array_equal(path.bounds, [each.min(axis=0), each.max(axis=0)])


def test_bounds_tilted():
    # a half circle from 0 to 180 degrees tilted about X by `tilt` has an
    # AABB of `center + radius * [[-1, 0, 0], [1, cos(tilt), sin(tilt)]]`
    from trimesh.path.entities import Arc

    random = g.np.random.default_rng(7)
    angle = g.np.radians([0.0, 60.0, 180.0])
    for tilt in random.uniform(0.0, g.np.pi / 2.0, 100):
        radius, center = random.uniform(0.01, 100.0), random.uniform(-1e3, 1e3, 3)
        unit = [
            g.np.cos(angle),
            g.np.sin(angle) * g.np.cos(tilt),
            g.np.sin(angle) * g.np.sin(tilt),
        ]
        three = center + radius * g.np.column_stack(unit)[:: random.choice([-1, 1])]
        truth = center + radius * g.np.array(
            [[-1, 0, 0], [1, g.np.cos(tilt), g.np.sin(tilt)]]
        )
        bounds = Arc(points=[0, 1, 2]).bounds(three)
        assert g.np.allclose(bounds, truth, rtol=0.0, atol=g.tol.merge)


def test_multiroot():
    """
    Test a Path2D object containing polygons nested in
    the interiors of other polygons.
    """
    inner = g.trimesh.creation.annulus(r_min=0.5, r_max=0.6, height=1.0)
    outer = g.trimesh.creation.annulus(r_min=0.9, r_max=1.0, height=1.0)
    m = inner + outer

    s = m.section(plane_normal=[0, 0, 1], plane_origin=[0, 0, 0])
    p = s.to_2D()[0]

    assert len(p.polygons_closed) == 4
    assert len(p.polygons_full) == 2
    assert len(p.root) == 2
    g.check_path2D(p)


def test_circle_is_closed():
    path = g.trimesh.path.creation.circle(radius=2, segments=8)
    path += g.trimesh.path.creation.circle(radius=1, segments=8)

    assert len(path.discrete) == 2
    for d in path.discrete:
        assert (d[0] == d[-1]).all(), g.np.linalg.norm(d[0] - d[-1])


@g.pytest.mark.parametrize("far_x", [100.0, 500.0, 1000.0, 2000.0, 5000.0])
def test_near_full_arc_large_extent(far_x):
    """
    A near-full open arc must not collapse its endpoints when another
    entity makes the overall drawing scale large.
    """
    radius = 10.0
    span_deg = 359.9
    expected_arc_len = radius * g.np.radians(span_deg)
    drawing = "".join(
        (
            "0\nSECTION\n2\nENTITIES\n",
            f"0\nARC\n8\n0\n10\n0\n20\n0\n40\n{radius}\n50\n0\n51\n{span_deg}\n",
            f"0\nLINE\n8\n0\n10\n{far_x}\n20\n0\n11\n{far_x + 1.0}\n21\n0\n",
            "0\nENDSEC\n0\nEOF\n",
        )
    )
    path = g.trimesh.load_path(g.io_wrap(drawing), file_type="dxf")

    for _ in range(2):
        arcs = [e for e in path.entities if isinstance(e, g.trimesh.path.entities.Arc)]
        assert len(arcs) == 1
        assert len(path.entities) == 2
        arc = arcs[0]
        assert arc.is_valid
        assert not arc.closed
        assert g.np.isclose(path.length, expected_arc_len + 1.0, rtol=1e-6)
        assert g.np.allclose(
            path.bounds,
            [[-radius, -radius], [far_x + 1.0, radius]],
            atol=1e-4,
        )
        discrete = arc.discrete(path.vertices, scale=path.scale)
        assert g.np.isfinite(discrete).all()
        assert g.np.allclose(g.np.linalg.norm(discrete, axis=1), radius, atol=1e-6)
        chord_len = g.np.linalg.norm(g.np.diff(discrete, axis=0), axis=1).sum()
        assert g.np.isclose(chord_len, expected_arc_len, rtol=1e-3)
        # re-running process() must be idempotent
        path.process()


@g.pytest.mark.parametrize("duplicate_vertex", [False, True])
@g.pytest.mark.parametrize("far_x", [500.0, 1000.0, 5000.0])
def test_near_full_arc_preserves_line_connection(duplicate_vertex, far_x):
    """
    Protecting near-full arc endpoints must keep attached lines connected
    whether they share the vertex index or duplicate the coordinates.
    """
    points = g.trimesh.path.arc.to_threepoint([0, 0], 10.0, [0.0, g.np.radians(359.9)])
    vertices = g.np.vstack(
        [points, points[-1] + [0.0, -1.0], [far_x, 0.0], [far_x + 1.0, 0.0], points[-1]]
    )
    path = g.trimesh.path.Path2D(
        vertices=vertices,
        entities=[
            g.trimesh.path.entities.Arc([0, 1, 2]),
            g.trimesh.path.entities.Line([6 if duplicate_vertex else 2, 3]),
            g.trimesh.path.entities.Line([4, 5]),
        ],
        process=False,
    )
    path.merge_vertices()
    arc, attached, _ = path.entities
    assert arc.is_valid
    assert arc.points[-1] == attached.points[0]
    assert g.np.allclose(
        path.vertices[attached.points[0]], points[-1], atol=1e-12, rtol=0
    )


def test_near_full_arc_attached_line_before_arc_with_tolerance():
    """
    When an attached line appears before the arc in the vertex array and has
    sub-tolerance CAD rounding offset, local bucket refinement must keep the
    line attached to its arc endpoint and close a loop across the small gap.
    """
    points = g.trimesh.path.arc.to_threepoint([0, 0], 10.0, [0.0, g.np.radians(359.9)])
    eps = g.np.array([0.0, 1e-6])
    # put the closing line vertices BEFORE the arc so the coarse bucket's first
    # representative is a line endpoint with a 1e-6 offset
    vertices = g.np.vstack(
        [
            points[2] + eps,
            points[0] + eps,
            points,
            [[2000.0, 0.0], [2001.0, 0.0]],
        ]
    )
    path = g.trimesh.path.Path2D(
        vertices=vertices,
        entities=[
            g.trimesh.path.entities.Line([0, 1]),
            g.trimesh.path.entities.Arc([2, 3, 4]),
            g.trimesh.path.entities.Line([5, 6]),
        ],
        vertex_attributes={"idx": g.np.arange(len(vertices))},
        process=True,
    )
    closing, arc, _ = path.entities
    assert arc.is_valid
    assert len(path.vertex_attributes["idx"]) == len(path.vertices)
    assert closing.points[0] == arc.points[2]
    assert closing.points[1] == arc.points[0]
    assert len(path.paths) == 1
    assert path.polygons_closed[0].is_valid
    expected_len = (
        10.0 * g.np.radians(359.9) + g.np.linalg.norm(points[0] - points[2]) + 1.0
    )
    assert g.np.isclose(path.length, expected_len, rtol=1e-5)
    assert path.area <= g.np.pi * 10.0**2
    assert g.np.isclose(path.area, g.np.pi * 10.0**2, rtol=2e-3)


def test_small_closed_arc_and_3d_arc_large_extent():
    """
    A small closed circle and a 3D near-full arc should also survive
    vertex merging in large-extent drawings.
    """
    circle_pts = g.trimesh.path.arc.to_threepoint([0.0, 0.0], 0.02)
    path_2d = g.trimesh.path.Path2D(
        vertices=g.np.vstack([circle_pts, [[2000.0, 0.0], [2001.0, 0.0]]]),
        entities=[
            g.trimesh.path.entities.Arc([0, 1, 2], closed=True),
            g.trimesh.path.entities.Line([3, 4]),
        ],
        process=True,
    )
    assert len(path_2d.entities) == 2
    assert path_2d.entities[0].is_valid
    assert g.np.isclose(path_2d.length, 2.0 * g.np.pi * 0.02 + 1.0, rtol=1e-6)

    arc_2d = g.trimesh.path.arc.to_threepoint(
        [0.0, 0.0], 10.0, [0.0, g.np.radians(359.9)]
    )
    arc_3d = g.trimesh.util.stack_3D(arc_2d)
    path_3d = g.trimesh.path.Path3D(
        vertices=g.np.vstack([arc_3d, [[2000.0, 0.0, 5.0], [2001.0, 0.0, 5.0]]]),
        entities=[
            g.trimesh.path.entities.Arc([0, 1, 2]),
            g.trimesh.path.entities.Line([3, 4]),
        ],
        process=True,
    )
    assert len(path_3d.entities) == 2
    assert path_3d.entities[0].is_valid
    assert g.np.isclose(path_3d.length, 10.0 * g.np.radians(359.9) + 1.0, rtol=1e-6)


def test_coincident_arc_points_degenerate():
    """
    Coincident arc points must raise ValueError in arc_center rather than
    returning NaN, must not crash discretize_arc, and must be dropped as
    degenerate in Path.merge_vertices.
    """
    coincident = g.np.array([[10.0, 0.0], [-10.0, 0.0], [10.0, 0.0]])
    with g.pytest.raises(ValueError):
        g.trimesh.path.arc.arc_center(coincident)

    discrete = g.trimesh.path.arc.discretize_arc(coincident)
    assert g.np.isfinite(discrete).all()

    path = g.trimesh.path.Path2D(
        vertices=g.np.array([[10.0, 0.0], [-10.0, 0.0], [0.0, 0.0], [1.0, 0.0]]),
        entities=[
            g.trimesh.path.entities.Arc([0, 1, 0]),
            g.trimesh.path.entities.Line([2, 3]),
        ],
        process=True,
    )
    assert len(path.entities) == 1
    assert isinstance(path.entities[0], g.trimesh.path.entities.Line)
    assert g.np.isclose(path.length, 1.0)


@g.pytest.mark.parametrize("eps", [0.0, 1e-16, 1e-160])
@g.pytest.mark.parametrize("closed", [False, True])
def test_arc_bounds_colinear_and_near_colinear(eps, closed):
    """
    Strictly colinear and near-colinear degenerate arcs must fall back to
    their control-point AABB without overflow or RuntimeWarning.
    """
    import warnings

    pts = g.np.array([[[0.0, 0.0], [1.0, eps], [2.0, 0.0]]])
    expected = g.np.array([[[0.0, 0.0], [2.0, eps]]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        bounds = g.trimesh.path.arc.arc_bounds(pts, [closed])
    assert g.np.allclose(bounds, expected, atol=0.0, rtol=0.0)


@g.pytest.mark.parametrize("reverse", [False, True])
def test_near_full_arc_large_offset_rotated(reverse):
    """
    A near-full arc translated to large coordinates with a non-axis-aligned
    start angle (CCW or CW) must preserve length, bounds, and discretization.
    """
    center = g.np.array([1e6, -2e6])
    radius = 10.0
    start_rad = g.np.radians(37.5)
    span_rad = g.np.radians(359.9)
    arc_pts = g.trimesh.path.arc.to_threepoint(
        center, radius, [start_rad, start_rad + span_rad]
    )
    if reverse:
        arc_pts = arc_pts[::-1]
    far_line = g.np.array([center + [2000.0, 0.0], center + [2001.0, 0.0]])
    path = g.trimesh.path.Path2D(
        vertices=g.np.vstack([arc_pts, far_line]),
        entities=[
            g.trimesh.path.entities.Arc([0, 1, 2]),
            g.trimesh.path.entities.Line([3, 4]),
        ],
        process=True,
    )
    arc = path.entities[0]
    assert arc.is_valid
    assert not arc.closed
    expected_arc_len = radius * span_rad
    assert g.np.isclose(path.length, expected_arc_len + 1.0, rtol=1e-6)
    assert g.np.allclose(
        path.bounds,
        [center - [radius, radius], center + [2001.0, radius]],
        atol=1e-4,
    )
    discrete = arc.discrete(path.vertices, scale=path.scale)
    assert g.np.isfinite(discrete).all()
    assert g.np.allclose(g.np.linalg.norm(discrete - center, axis=1), radius, atol=1e-5)
    chord_len = g.np.linalg.norm(g.np.diff(discrete, axis=0), axis=1).sum()
    assert g.np.isclose(chord_len, expected_arc_len, rtol=1e-3)


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()

    # test_circle_is_closed()
    test_arclength()
