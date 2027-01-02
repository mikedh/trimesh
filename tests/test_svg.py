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
    a.entities[0].metadata.update(id="A", mesh="part")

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
    assert aX.entities[0].metadata == a.entities[0].metadata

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

    # SVG specifies skewX as [1 0 tan(a) 1 0 0] and skewY as [1 tan(a) 0 1 0 0]
    skew = g.np.tan(g.np.radians(30))
    assert g.np.allclose(
        tf("skewX(30) skewY(-30)"),
        [[[1, skew, 0], [0, 1, 0], [0, 0, 1]], [[1, 0, 0], [-skew, 1, 0], [0, 0, 1]]],
    )


def test_transform_comma_separators():
    from trimesh.path.exchange.svg_io import transform_to_matrices as tf

    # transforms may be separated by commas as well as whitespace
    transforms = ["translate(10 20)", "scale(2)", "rotate(90)", "matrix(1 0 0 1 3 4)"]
    expected = tf(" ".join(transforms))
    assert len(expected) == len(transforms)
    for separator in (",", ", ", " , ", "\n", ",\n  ", "\t,\t", "\r\n,\r\n"):
        g.np.testing.assert_allclose(tf(separator.join(transforms)), expected)
        # a trailing separator isn't another transform
        g.np.testing.assert_allclose(tf(separator.join([*transforms, ""])), expected)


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


def test_elliptical_arc():
    for d, radii, area in (
        ("M 2 0 A 2 1 0 0 0 -2 0 Z", (2, 1), g.np.pi),
        ("M 2 0 A 2 1 0 0 1 -2 0 Z", (2, 1), g.np.pi),
        ("M 0 2 A 2 1 90 0 1 0 -2 Z", (1, 2), g.np.pi),
        ("M -2 0 A 2 1 0 0 1 2 0 A 2 1 0 0 1 -2 0 Z", (2, 1), 2 * g.np.pi),
    ):
        svg = f'<svg xmlns="http://www.w3.org/2000/svg"><path d="{d}"/></svg>'
        path = g.trimesh.load_path(g.io_wrap(svg), file_type="svg")
        # arcs of an ellipse centered at the origin: every point of
        # the discrete curve has to be on that ellipse, not on a circle
        (discrete,) = path.discrete
        assert g.np.allclose(g.np.hypot(*(discrete / radii).T), 1.0)
        assert g.np.isclose(path.area, area, rtol=1e-2)


def test_flat_arc():
    # a zero radius is a straight line and an arc to the same point is nothing
    for d in ("M 0 0 A 5 0 0 0 1 10 0", "M 0 0 L 10 0 M 5 0 A 2 1 0 0 1 5 0"):
        svg = f'<svg xmlns="http://www.w3.org/2000/svg"><path d="{d}"/></svg>'
        path = g.trimesh.load_path(g.io_wrap(svg), file_type="svg")
        assert g.np.allclose(path.extents, [10, 0])
        assert g.np.isclose(path.length, 10.0)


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
