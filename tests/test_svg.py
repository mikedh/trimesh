try:
    from . import generic as g
except BaseException:
    import generic as g


def test_svg():
    for d in g.get_2D():
        if g.np.isclose(d.area, 0.0):
            continue
        # export and reload the exported SVG
        loaded = g.trimesh.load(
            g.trimesh.util.wrap_as_stream(d.export(file_type="svg")), file_type="svg"
        )

        # we only have line and arc primitives as SVG
        # export and import
        if all(i.__class__.__name__ in ["Line", "Arc"] for i in d.entities):
            # perimeter should stay the same-ish
            # on export/import
            assert g.np.isclose(d.length, loaded.length, rtol=0.01)

            assert len(d.entities) == len(loaded.entities)

            path_str = g.trimesh.path.exchange.svg_io.export_svg(d, return_path=True)
            assert isinstance(path_str, str)
            assert len(path_str) > 0


def test_svg_segments():
    # every entity written as SVG path data with trimkit reads back as the
    # same kinds with bit-identical coordinates at every point it names
    svg_io = g.trimesh.path.exchange.svg_io
    if svg_io.svg_parse is None:
        return
    from trimkit.exchange import SvgKind

    # the columns of `points` each kind writes into path data
    written = {
        SvgKind.LINE: [0, 3],
        SvgKind.QUADRATIC: [0, 1, 3],
        SvgKind.CUBIC: [0, 1, 2, 3],
        SvgKind.ARC: [0, 3],
    }
    for drawing in g.get_2D():
        for entity in drawing.entities:
            vertices, segments = svg_io.entity_to_segments(entity, drawing.vertices)
            # 17 significant digits round trips every double
            parsed_vertices, parsed = svg_io.svg_parse(
                svg_io.svg_string(vertices, segments, digits=17)
            )
            assert g.np.array_equal(parsed["kind"], segments["kind"])
            for kind, columns in written.items():
                mask = segments["kind"] == kind
                assert g.np.array_equal(
                    parsed_vertices[parsed["points"][mask][:, columns]],
                    vertices[segments["points"][mask][:, columns]],
                )


def test_arc_pieces():
    # arcs of every sweep in both directions export and load back as the
    # one arc they are: every reloaded point on its circle and inside its
    # sweep, with the same length
    if g.trimesh.path.exchange.svg_io.svg_string is None:
        return
    from trimesh.path.entities import Arc

    random = g.np.random.default_rng(7)
    for sweep in [0.3, 2.0, 2.1, 3.0, g.np.pi, 3.3, 4.5, 6.0, g.np.pi * 2.0]:
        for direction in [1.0, -1.0]:
            center = random.uniform(-5.0, 5.0, 2)
            radius = random.uniform(0.5, 3.0)
            start = random.uniform(0.0, g.np.pi * 2.0)
            closed = bool(sweep == g.np.pi * 2.0)
            # a closed arc is any three distinct points on its circle
            fractions = g.np.array([0.0, 0.5, 1.0])
            if closed:
                fractions = g.np.array([0.0, 1.0, 2.0]) / 3.0
            angles = start + direction * sweep * fractions
            path = g.trimesh.path.Path2D(
                entities=[Arc(points=[0, 1, 2], closed=closed)],
                vertices=center
                + radius * g.np.column_stack((g.np.cos(angles), g.np.sin(angles))),
            )
            loaded = g.trimesh.load(
                g.trimesh.util.wrap_as_stream(path.export(file_type="svg")),
                file_type="svg",
            )
            assert len(loaded.entities) == 1
            assert all(entity.closed == closed for entity in loaded.entities)
            assert g.np.isclose(loaded.length, path.length, rtol=1e-9)
            for entity in loaded.entities:
                assert type(entity).__name__ == "Arc"
                relative = entity.discrete(loaded.vertices) - center
                assert g.np.allclose(
                    g.np.linalg.norm(relative, axis=1), radius, atol=g.tol.merge * radius
                )
                swept = g.np.mod(
                    direction * (g.np.arctan2(relative[:, 1], relative[:, 0]) - start)
                    + g.tol.merge,
                    g.np.pi * 2.0,
                )
                assert (swept <= sweep + g.tol.merge * 2.0).all()


def test_circle_two_arcs():
    # a circle as trimesh has always written it, two half turns to 13
    # decimals, whose centers are only equal to about the square root of
    # those decimals: arcs join only about exactly one center, so it loads
    # as arcs that each lie on that circle and together make one full turn
    template = (
        "M {x:0.13f},{y:0.13f}a{r:0.13f},{r:0.13f},0,1,0,{d:0.13f},0"
        + "a{r:0.13f},{r:0.13f},0,1,0,-{d:0.13f},0Z"
    )
    svg_io = g.trimesh.path.exchange.svg_io
    random = g.np.random.default_rng(0)
    for x, y, r in random.uniform(0.1, 100.0, (200, 3)):
        path_string = template.format(x=x - r, y=y, r=r, d=r * 2.0)
        path = g.trimesh.load_path(svg_io.svg_to_path(path_string=path_string))
        assert all(type(e).__name__ == "Arc" for e in path.entities)
        for arc in path.entities:
            info = arc.center(path.vertices)
            assert g.np.allclose([*info.center, info.radius], [x, y, r], atol=r * 1e-5)
        assert g.np.isclose(path.length, 2.0 * g.np.pi * r, rtol=1e-5)


def test_elliptical_arc():
    # a quarter of the ellipse `(x / 2)**2 + y**2 == 1` loads as circular
    # arcs through points of it, from its start to its end
    svg_io = g.trimesh.path.exchange.svg_io
    path = g.trimesh.load_path(svg_io.svg_to_path(path_string="M 2 0 A 2 1 0 0 1 0 1"))
    named = path.vertices[g.np.concatenate([e.points for e in path.entities])]
    assert g.np.allclose(((named / [2.0, 1.0]) ** 2).sum(axis=1), 1.0)
    assert g.np.array_equal(named[[0, -1]], [[2.0, 0.0], [0.0, 1.0]])
    # three quarters of a unit circle in one command is one arc
    path = g.trimesh.load_path(svg_io.svg_to_path(path_string="M 1 0 A 1 1 0 1 1 0 -1"))
    assert len(path.entities) == 1
    assert g.np.isclose(path.length, g.np.pi * 1.5)


def test_shape_default_attributes():
    # per the SVG spec omitted x, y, cx, cy, x1, y1, x2 and y2 default to zero
    template = '<svg xmlns="http://www.w3.org/2000/svg">{}</svg>'
    for body, bounds in [
        ('<rect width="20" height="30"/>', [[0, 0], [20, 30]]),
        ('<rect y="5" width="20" height="30"/>', [[0, 5], [20, 35]]),
        ('<circle r="10"/>', [[-10, -10], [10, 10]]),
        ('<circle cx="5" r="10"/>', [[-5, -10], [15, 10]]),
        ('<line x2="10" y2="20"/>', [[0, 0], [10, 20]]),
        ('<line x1="1" x2="10" y2="20"/>', [[1, 0], [10, 20]]),
    ]:
        loaded = g.trimesh.load(
            g.trimesh.util.wrap_as_stream(template.format(body)), file_type="svg"
        )
        assert g.np.allclose(loaded.bounds, bounds), body


def test_layer():
    from shapely.geometry import Point

    # create two disjoint circles and apply layers
    a = g.trimesh.load_path(Point([0, 0]).buffer(1))
    a.apply_layer("ACIRCLE")

    b = g.trimesh.load_path(Point([2, 0]).buffer(1))
    b.apply_layer("BCIRCLE")

    assert id(a.entities[0]._metadata) != id(b.entities[0]._metadata)

    # combine two circles
    c = a + b

    # should be combined
    assert g.np.isclose(c.area, a.area + b.area)

    # export C with just layer of A
    aX = g.trimesh.load(
        g.io_wrap(c.export(file_type="svg", only_layers=["ACIRCLE"])), file_type="svg"
    )

    # export C with all layers
    cX = g.trimesh.load(
        g.io_wrap(c.export(file_type="svg", only_layers=None)), file_type="svg"
    )

    assert len(cX.entities) == len(c.entities)
    # should have skipped the layers
    assert len(aX.entities) == 1

    # make
    aR = g.trimesh.load(
        g.io_wrap(c.export(file_type="dxf", only_layers=["ACIRCLE"])), file_type="dxf"
    )

    assert g.np.isclose(aR.area, a.area)


def test_trans():
    from trimesh.path.exchange.svg_io import transform_to_matrices as tf

    # empty strings shouldn't have matrix
    assert len(tf("")) == 0

    # check translate with different whitespace
    a = tf("translate(1.1, 2.2      )")
    assert len(a) == 1
    assert g.np.allclose(a[0], [[1, 0, 1.1], [0, 1, 2.2], [0, 0, 1]])
    a = tf(" translate(1.1    1.2   )       ")
    assert len(a) == 1
    assert g.np.allclose(a[0], [[1, 0, 1.1], [0, 1, 1.2], [0, 0, 1]])
    # a single value is `tx` with an implicit `ty` of zero
    a = tf("translate(5)")
    assert len(a) == 1
    assert g.np.allclose(a[0], [[1, 0, 5], [0, 1, 0], [0, 0, 1]])

    a = tf(
        " translate(1.1    1.2   )       "
        + "matrix (  {} {} {} {} {} {})".format(*g.np.arange(6))
    )
    assert len(a) == 2
    # check the translate
    assert g.np.allclose(a[0], [[1, 0, 1.1], [0, 1, 1.2], [0, 0, 1]])
    # check the matrix string
    assert g.np.allclose(a[1], [[0, 2, 4], [1, 3, 5], [0, 0, 1]])


@g.pytest.mark.parametrize(
    "angle, cosine, sine",
    [
        (0, 1, 0),
        (90, 0, 1),
        (-90, 0, -1),
        (180, -1, 0),
        (360, 1, 0),
        (450, 0, 1),
        (30, 3**0.5 / 2, 0.5),
    ],
)
@g.pytest.mark.parametrize("point", [None, (2, 3)])
@g.pytest.mark.parametrize("separator", [" ", ","])
def test_rotation_matrix(angle, cosine, sine, point, separator):
    from trimesh.path.exchange.svg_io import transform_to_matrices

    values = [angle] if point is None else [angle, *point]
    matrix = transform_to_matrices(f"rotate({separator.join(map(str, values))})")
    x, y = (0, 0) if point is None else point
    # SVG specifies [cos(a), sin(a), -sin(a), cos(a), tx, ty].
    expected = [
        [cosine, -sine, x * (1 - cosine) + y * sine],
        [sine, cosine, y * (1 - cosine) - x * sine],
        [0, 0, 1],
    ]
    g.np.testing.assert_allclose(matrix, [expected], atol=1e-12, rtol=0)


@g.pytest.mark.parametrize("on_group", [False, True])
@g.pytest.mark.parametrize(
    "transform, expected",
    [
        ("rotate(0)", [[1, 2], [3, 2], [1, 4]]),
        ("rotate(90)", [[-2, 1], [-2, 3], [-4, 1]]),
        ("rotate(-90)", [[2, -1], [2, -3], [4, -1]]),
        ("rotate(90 2 3)", [[3, 2], [3, 4], [1, 2]]),
        ("translate(10 20) rotate(90)", [[8, 21], [8, 23], [6, 21]]),
    ],
)
def test_load_rotation(on_group, transform, expected):
    path = '<path d="M 1 2 L 3 2 L 1 4 Z"/>'
    if on_group:
        element = f'<g transform="{transform}">{path}</g>'
    else:
        element = path.replace("<path ", f'<path transform="{transform}" ')
    svg = f'<svg xmlns="http://www.w3.org/2000/svg">{element}</svg>'
    loaded = g.trimesh.load_path(g.io_wrap(svg), file_type="svg")
    expected = g.np.asarray(expected)
    assert loaded.vertices.shape == expected.shape
    # Path processing may reorder vertices: require a bijection to known points.
    matches = g.np.linalg.norm(loaded.vertices[:, None] - expected, axis=2) < 1e-12
    assert (matches.sum(axis=0) == 1).all()
    assert (matches.sum(axis=1) == 1).all()


def test_nested_rotation():
    from trimesh.path.exchange.svg_io import element_transform, etree

    tree = etree.fromstring(
        '<g transform="translate(10 20)"><g transform="rotate(90)"><path/></g></g>'
    )
    matrix = element_transform(tree[0][0])
    g.np.testing.assert_allclose(
        matrix, [[0, -1, 10], [1, 0, 20], [0, 0, 1]], atol=1e-12, rtol=0
    )


def test_roundtrip():
    """
    Check to make sure a roundtrip from both a Scene and a
    Path2D results in the same file on both sides
    """
    for fn in ["2D/250_cycloidal.DXF", "2D/tray-easy1.dxf"]:
        p = g.get_mesh(fn)
        assert isinstance(p, g.trimesh.path.Path2D)
        # load the exported SVG
        r = g.trimesh.load(
            g.trimesh.util.wrap_as_stream(p.export(file_type="svg")), file_type="svg"
        )
        assert isinstance(r, g.trimesh.path.Path2D)
        assert g.np.isclose(r.length, p.length)
        assert g.np.isclose(r.area, p.area)

        assert set(r.metadata.keys()) == set(p.metadata.keys())

        s = g.trimesh.scene.split_scene(p)

        as_svg = s.export(file_type="svg")
        assert isinstance(s, g.trimesh.Scene)
        r = g.trimesh.load(g.trimesh.util.wrap_as_stream(as_svg), file_type="svg")
        assert isinstance(r, g.trimesh.Scene)
        assert s.metadata == r.metadata

        # make sure every geometry name matches exactly
        assert set(s.geometry.keys()) == set(r.geometry.keys())

        # check to see if every geometry has the same metadata
        for geom in s.geometry.keys():
            a, b = s.geometry[geom], r.geometry[geom]
            assert a.metadata == b.metadata
            assert g.np.isclose(a.length, b.length)
            assert g.np.isclose(a.area, b.area)
            assert a.body_count == b.body_count

        # assert r.metadata["file_path"].endswith(fn[3:])


def test_shapes():
    # the "basic shapes" example from the mozilla SVG docs
    p = g.trimesh.load_path(
        g.trimesh.util.wrap_as_stream("""<?xml version="1.0" standalone="no"?>
<svg width="200" height="250" version="1.1" xmlns="http://www.w3.org/2000/svg">

  <rect x="10" y="10" width="30" height="30" stroke="black" fill="transparent" stroke-width="5"/>
  <rect x="60" y="10" rx="10" ry="10" width="30" height="30" stroke="black" fill="transparent" stroke-width="5"/>

  <circle cx="25" cy="75" r="20" stroke="red" fill="transparent" stroke-width="5"/>
  <ellipse cx="75" cy="75" rx="20" ry="5" stroke="red" fill="transparent" stroke-width="5"/>

  <line x1="10" x2="50" y1="110" y2="150" stroke="orange" stroke-width="5"/>
  <polyline points="60 110 65 120 70 115 75 130 80 125 85 140 90 135 95 150 100 145"
      stroke="orange" fill="transparent" stroke-width="5"/>

  <polygon points="50 160 55 180 70 180 60 190 65 205 50 195 35 205 40 190 30 180 45 180"
      stroke="green" fill="transparent" stroke-width="5"/>

  <path d="M20,230 Q40,205 50,230 T90,230" fill="none" stroke="blue" stroke-width="5"/>
</svg>
"""),
        file_type="svg",
    )

    # should have gotten the closed circle
    assert any(e.closed for e in p.entities if isinstance(e, g.trimesh.path.entities.Arc))

    assert len(p.entities) >= 8


def test_rect_bounds():
    """
    Check to make sure we're handling rectangle scale correctly
    """

    def get_bounds(path) -> set:
        # get the bounds of every entity as a set of flat integer tuples
        return {
            tuple(e.bounds(path.vertices).ravel().round().astype(int).tolist())
            for e in path.entities
        }

    # pairs of svg file with shapes and transforms
    # and an evaluated-by-inkscape path string with all transforms fully baked
    truths = g.data["svg_transform_truth"]
    assert len(truths) >= 7

    for pair in truths:
        # shapes with scale, translation, etc
        ours = g.trimesh.load_path(
            g.trimesh.util.wrap_as_stream(pair["svg"]),
            file_type="svg",
        )

        # converted to a path string using inkscape, i.e. "truth"
        truth = g.trimesh.path.Path2D(
            **g.trimesh.path.exchange.svg_io.svg_to_path(path_string=pair["truth"])
        )
        # make sure we don't accept empty results
        assert len(ours.entities) > 0

        # the set of entity AABB should match inkscape's output exactly
        bounds_ours = get_bounds(ours)
        bounds_truth = get_bounds(truth)
        if bounds_ours != bounds_truth:
            raise ValueError(f"{bounds_ours} != {bounds_truth}\nfor:\n{pair['truth']}")


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    # test_roundtrip()
    test_rect_bounds()
