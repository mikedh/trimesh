try:
    from . import generic as g
except BaseException:
    import generic as g


def test_edges():
    """
    Test edges_to_polygon
    """
    m = g.get_mesh("featuretype.STL")

    # get a polygon for the second largest facet
    index = m.facets_area.argsort()[-2]
    normal = m.facets_normal[index]
    origin = m._cache["facets_origin"][index]
    T = g.trimesh.geometry.plane_transform(origin, normal)
    vertices = g.trimesh.transform_points(m.vertices, T)[:, :2]

    # find boundary edges for the facet
    edges = m.edges_sorted.reshape((-1, 6))[m.facets[index]].reshape((-1, 2))
    group = g.trimesh.grouping.group_rows(edges, require_count=1)

    # run the polygon conversion
    polygon = g.trimesh.path.polygons.edges_to_polygons(
        edges=edges[group], vertices=vertices
    )

    assert len(polygon) == 1
    assert g.np.isclose(polygon[0].area, m.facets_area[index])

    # try transforming the polygon around
    M = g.np.eye(3)
    M[0][2] = 10.0
    P2 = g.trimesh.path.polygons.transform_polygon(polygon[0], M)
    distance = (
        g.np.array(P2.centroid.coords)[0] - g.np.array(polygon[0].centroid.coords)[0]
    )
    assert g.np.allclose(distance, [10.0, 0])


def test_random_polygon():
    """
    Test creation of random polygons
    """
    p = g.trimesh.path.polygons.random_polygon(seed=0)
    assert p.area > 0.0
    assert p.is_valid


def test_polygon_sample():
    """
    Test random sampling of polygons
    """

    p = g.Point([0, 0]).buffer(1.0)
    count = 100

    s = g.trimesh.path.polygons.sample(p, count=count, seed=0)
    assert len(s) <= count
    assert s.shape[1] == 2

    radius = (s**2).sum(axis=1).max()
    assert radius < (1.0 + 1e-8)

    # test Path2D sample wiring
    path = g.trimesh.load_path(p)
    s = path.sample(count=count)
    assert len(s) <= count
    assert s.shape[1] == 2
    radius = (s**2).sum(axis=1).max()
    assert radius < (1.0 + 1e-8)

    # try getting OBB of samples
    _T, extents = g.trimesh.path.polygons.polygon_obb(s)
    # OBB of samples should be less than diameter of circle
    diameter = g.np.ptp(g.np.reshape(p.bounds, (2, 2)), axis=0).max()
    assert (extents <= diameter).all()

    # test sampling with multiple bodies
    for i in range(3):
        assert g.np.isclose(path.area, p.area * (i + 1))
        path = path + g.trimesh.load_path(g.Point([(i + 2) * 2, 0]).buffer(1.0))
        s = path.sample(count=count)
        assert s.shape[1] == 2

    # try a polygon with a low area/aabb-area ratio to
    # check the iteration loop.
    p = g.Polygon([[0, 0], [1, 1], [0.5 - 1e-3, 0.5], [0, 0]])
    s = g.trimesh.path.polygons.sample(polygon=p, count=100, seed=0)


def test_project():
    m = g.trimesh.creation.icosphere(subdivisions=4)

    p = [g.trimesh.path.polygons.projected(m, normal=n) for n in g.random((100, 3))]

    # sphere projection should never have interiors
    assert all(len(i.interiors) == 0 for i in p)
    # sphere projected area should always be close to pi
    assert g.np.allclose([i.area for i in p], g.np.pi, atol=0.05)


def test_project_backface():
    m = g.trimesh.Trimesh(vertices=[[0, 0, 0], [0, 1, 0], [1, 0, 0]], faces=[[0, 1, 2]])

    # check ignore_sign argument
    front = m.projected(m.face_normals[0], ignore_sign=False)
    assert len(front.entities) == 1
    front = m.projected(m.face_normals[0], ignore_sign=True)
    assert len(front.entities) == 1

    back = m.projected(-m.face_normals[0], ignore_sign=False)
    assert len(back.entities) == 0
    back = m.projected(-m.face_normals[0], ignore_sign=True)
    assert len(back.entities) == 1


def test_project_multi():
    for ignore_sign, precise in g.itertools.combinations([True, False] * 2, 2):
        mesh = g.trimesh.creation.box() + g.trimesh.creation.box().apply_translation(
            [3, 0, 0]
        )
        proj = mesh.projected(normal=[0, 0, 1], ignore_sign=ignore_sign, precise=precise)

        assert mesh.body_count == 2
        assert len(proj.root) == 2
        assert g.np.isclose(proj.area, 2.0)


def test_second_moment():
    def rectangle(extents):
        # return the boundary of an origin-centered
        # rectangle as a numpy array
        a = g.np.abs(g.np.array(extents) / 2.0)
        lower, upper = -a, a
        return g.np.array([lower, [upper[0], lower[1]], upper, [lower[0], upper[1]]])

    def poly(bh, bhi=None):
        # return a rectangle centered at the origin
        # as a shapely Polygon
        shell = rectangle(bh)
        if bhi is not None:
            holes = [rectangle(bhi)]
        else:
            holes = []
        return Polygon(shell=shell, holes=holes)

    def poly_corner(bh):
        # return a rectangle with one corner
        # at the origin and the rest in positive space
        shell = rectangle(bh)
        shell += shell.min(axis=0)
        return Polygon(shell=shell)

    def poly_doublecorner(bh):
        # returns two equal sized rectangles as one polygon
        # Same as poly_corner(), but the rectangle gets
        # mirrored by 180 deg at the origin
        # This puts the centroid in the origin with Ixy != 0
        shell_1 = rectangle(bh)
        shell_1 += shell_1.min(axis=0)
        shell_2 = -shell_1
        shell = g.np.concatenate(
            (shell_1[2:, :], shell_1[:2, :], shell_2[2:, :], shell_2[:2, :]), axis=0
        )
        return Polygon(shell=shell)

    def truth(bh, bhi=None):
        # return the analytical second moment of area
        # for a rectangle with centroid at the origin
        # and width-height of `bh` and an interior
        # rectangle width-height of `bhi`
        if bhi is None:
            bhi = g.np.zeros(2)
        b, h = bh
        bi, hi = bhi
        return (
            g.np.array(
                [b * h**3 - bi * hi**3, h * b**3 - hi * bi**3, 0.0],
                dtype=g.np.float64,
            )
            / 12
        )

    def truth_corner(bh):
        # check a rectangle with one corner
        # at the origin and the rest in positive space
        b, h = bh
        return g.np.array(
            [b * h**3 / 3.0, h * b**3 / 3.0, 0.5 * b**2 * 0.5 * h**2],
            dtype=g.np.float64,
        )

    from shapely.geometry import Polygon

    from trimesh.path.polygons import second_moments, transform_polygon

    heights = g.np.array([[0.01, 0.01], [1, 1], [10, 2], [3, 21]])
    for bh in heights:
        # check the second moment of a rectangle
        # as polygon is already centered, centered doesn't have any effect
        O_moments, O_principal_moments, O_alpha, O_transform = second_moments(
            poly(bh), return_centered=True
        )
        # check against wikipedia
        t = truth(bh)
        # for a centered rectangle, the principal axis are already aligned
        # with the frame axis
        assert g.np.allclose(O_moments, t)
        assert g.np.any(g.np.isclose(O_moments, O_principal_moments[0]))
        assert g.np.isclose(O_moments[2], 0)  # Ixy = 0
        assert g.np.isclose(O_alpha, 0)
        assert g.np.allclose(O_transform, g.np.eye(3))

        # now check a rectangle with the corner, so Ixy != 0

        # First we test with centering. The results should be same as
        # with the initially centered rectangles
        C_moments, C_principal_moments, C_alpha, C_transform = second_moments(
            poly_corner(bh), return_centered=True
        )
        assert g.np.allclose(O_moments, C_moments)
        assert g.np.allclose(O_principal_moments, C_principal_moments)
        assert g.np.isclose(O_alpha, C_alpha)
        assert g.np.allclose(O_transform[:, :2], C_transform[:, :2])

        # Now without centering
        moments = second_moments(poly_corner(bh), return_centered=False)
        t = truth_corner(bh)
        assert g.np.allclose(moments, t)

        # Now we will get the transform for a double rectangle. Then we will apply
        # the transform and test if Ixy == 0, alpha == 0 etc.
        C_moments, C_principal_moments, C_alpha, C_transform = second_moments(
            poly_doublecorner(bh), return_centered=True
        )
        # apply the outputted transform to the polygon
        T_polygon = transform_polygon(poly_doublecorner(bh), C_transform)
        # call the function on the transformed polygon
        T_moments, T_principal_moments, T_alpha, T_transform = second_moments(
            T_polygon, return_centered=True
        )
        assert g.np.any(g.np.isclose(T_moments, C_principal_moments[0]))
        assert g.np.allclose(C_principal_moments, T_principal_moments)
        assert g.np.isclose(T_alpha, 0, atol=1e-7)
        assert g.np.allclose(T_transform, g.np.eye(3))

        # check polygons with interior
        for bhi in heights:
            # only check if interior is smaller than exterior
            if not (bhi < bh).all():
                continue

            # check a rectangle with interiors
            c = second_moments(poly(bh, bhi), return_centered=False)
            t = truth(bh, bhi)
            assert g.np.allclose(c, t)


def test_second_moment_winding():
    # second moments should not depend on the winding of the rings
    from trimesh.path.polygons import second_moments

    # a 4x2 rectangle with two 1x1 holes centered at (-1, 0) and (1, 0)
    shell = g.np.array([[-2, -1], [2, -1], [2, 1], [-2, 1]])
    square = g.np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    holes = [square - [1, 0], square + [1, 0]]
    # `b * h**3 / 12` of the shell minus the holes, with the
    # parallel axis term `A * d**2` for the offset holes
    truth = [(4 * 2**3 - 2) / 12, (2 * 4**3 - 2) / 12 - 2, 0.0]

    # sweep every combination of exterior and hole windings
    for wind in g.itertools.product((1, -1), repeat=len(holes) + 1):
        polygon = g.Polygon(
            shell=shell[:: wind[0]],
            holes=[h[::w] for h, w in zip(holes, wind[1:])],
        )
        assert g.np.allclose(second_moments(polygon), truth)

    # and as they come back from a `Path2D`
    polygon = g.trimesh.load_path(polygon).polygons_full[0]
    assert g.np.allclose(second_moments(polygon), truth)


def test_second_moment_transform():
    # the transform should move any polygon to its principal axis frame
    from trimesh.path.polygons import second_moments, transform_polygon

    shell = g.np.array([[0, 0], [4, 0], [4, 1], [1, 1], [1, 3], [0, 3]])
    for scale in 10.0 ** g.np.arange(-4, 5):
        polygon = g.Polygon((shell + [3, 5]) * scale)
        _, principal, _, transform = second_moments(polygon, return_centered=True)
        moved = transform_polygon(polygon, transform)
        # moments about the origin are only the principal moments if the
        # centroid is at the origin and the axes are aligned
        Ixx, Iyy, Ixy = second_moments(moved)
        check = [max(Ixx, Iyy), min(Ixx, Iyy), Ixy]
        assert g.np.allclose(check, [*principal, 0.0], atol=1e-8 * principal[0])


def test_native_centroid():
    # check our native implementation of the shoelace algorithm
    # against the results from shapely which we use for native
    # checks of counter-clockwise 2D coordinate loops

    # get some polygons without interiors
    polygons = [g.Polygon(i) for i in g.data["nestable"]]
    # same data as (n, 2) float arrays
    coords = [g.np.array(i) for i in g.data["nestable"]]

    for p, c in zip(polygons, coords):
        # area will be signed with respect to counter-clockwise
        _ccw, area, centroid = g.trimesh.util.is_ccw(c, return_all=True)
        assert g.np.allclose(centroid, g.np.array(p.centroid.coords)[0])
        assert g.np.isclose(abs(area), p.area)


def test_enclosure_tree_none():
    # `paths_to_polygons` documents that unrecoverable geometry
    # produces `None` entries: `enclosure_tree` should never emit
    # a `None` polygon as a root curve
    # a closed "loop" with fewer than 4 vertices can not have
    # nonzero area and is documented to produce `None`
    degenerate = g.np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    polys = g.trimesh.path.polygons.paths_to_polygons([degenerate])
    assert len(polys) == 1
    assert polys[0] is None

    # single-polygon early exit used to return `roots=[0]` here
    # which crashed `Path2D.polygons_full` with
    # `'NoneType' object has no attribute 'exterior'`
    roots, contains = g.trimesh.path.polygons.enclosure_tree(polys)
    assert len(roots) == 0
    assert len(contains.nodes) == 0

    # multi-polygon path: `None` alongside a valid polygon
    # is excluded by the bounds check
    square = g.np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]])
    polys = g.trimesh.path.polygons.paths_to_polygons([degenerate, square])
    roots, contains = g.trimesh.path.polygons.enclosure_tree(polys)
    assert list(roots) == [1]


def test_polygons_full_none():
    # `Path2D.polygons_full` should skip root curves whose closed
    # polygon could not be recovered instead of raising
    # AttributeError on `None.exterior`. Simulate what
    # `mesh.section` produces in the wild for a degenerate slice:
    # `polygons_closed` containing `None` (documented behavior of
    # `paths_to_polygons`) alongside a valid polygon.
    square = g.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])

    class _Degenerate(g.trimesh.path.Path2D):
        # simulate one recovered and one unrecoverable circuit
        @property
        def polygons_closed(self):
            return g.np.array([None, square], dtype=object)

        @property
        def root(self):
            return [0, 1]

        @property
        def enclosure_directed(self):
            graph = g.nx.DiGraph()
            graph.add_nodes_from([0, 1])
            return graph

    path = _Degenerate(
        entities=[g.trimesh.path.entities.Line([0, 1])],
        vertices=g.np.array([[0.0, 0.0], [1.0, 1.0]]),
    )
    # used to raise AttributeError on the `None` root; correspondence
    # with `self.root` is preserved (unrecoverable entry stays `None`)
    full = path.polygons_full
    assert len(full) == len(path.root) == 2
    assert full[0] is None
    assert g.np.isclose(full[1].area, square.area)


def test_polygons_full_keyhole():
    # a 10x10 square with a 4x4 hole drawn as a single loop, plus an ordinary 1x1 hole
    d = "M0 5V0H10V10H0V5H3V7H7V3H3V5Z M1 8H2V9H1Z"
    svg = f'<svg xmlns="http://www.w3.org/2000/svg"><path d="{d}"/></svg>'
    path = g.trimesh.load_path(g.trimesh.util.wrap_as_stream(svg), file_type="svg")
    assert len(path.polygons_full) == 1
    # used to drop the keyhole and return 99
    assert g.np.isclose(path.area, 100 - 16 - 1)


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    test_polygon_sample()
