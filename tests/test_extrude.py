try:
    from . import generic as g
except BaseException:
    import generic as g


def test_extrusion():
    transform = next(g.random_transforms(1, translate=0.0))
    polygon = g.Point([0, 0]).buffer(0.5)
    e = g.trimesh.primitives.Extrusion(polygon=polygon, transform=transform)

    # will create an inflated version of the extrusion
    b = e.buffer(0.1)
    assert b.to_mesh().volume > e.to_mesh().volume
    assert b.contains(e.vertices).all()

    # try making it smaller
    b = e.buffer(-0.1)
    assert b.to_mesh().volume < e.to_mesh().volume
    assert e.contains(b.vertices).all()

    # try with negative height
    e = g.trimesh.primitives.Extrusion(polygon=polygon, height=-1.0, transform=transform)
    assert e.to_mesh().volume > 0.0

    # will create an inflated version of the extrusion
    b = e.buffer(0.1)
    assert b.to_mesh().volume > e.to_mesh().volume
    assert b.contains(e.vertices).all()

    # try making it smaller
    b = e.buffer(-0.1)
    assert b.to_mesh().volume < e.to_mesh().volume
    assert e.contains(b.vertices).all()

    # try with negative height and transform
    transform = [
        [1.0, 0.0, 0.0, -0.0],
        [0.0, 1.0, 0.0, 0.0],
        [-0.0, -0.0, -1.0, -0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    e = g.trimesh.primitives.Extrusion(polygon=polygon, height=-1.0, transform=transform)
    assert e.to_mesh().volume > 0.0

    for T in g.transforms:
        current = e.copy().apply_transform(T)
        # get the special case OBB calculation for extrusions
        obb = current.bounding_box_oriented
        # check to make sure shortcutted OBB is the right size
        assert g.np.isclose(obb.volume, current.to_mesh().bounding_box_oriented.volume)
        # use OBB transform to project vertices of extrusion to plane
        points = g.trimesh.transform_points(
            current.vertices, g.np.linalg.inv(obb.primitive.transform)
        )
        # half extents of calculated oriented bounding box
        half = (g.np.abs(obb.primitive.extents) / 2.0) + 1e-3
        # every vertex should be inside OBB
        assert (points > -half).all()
        assert (points < half).all()

        assert current.direction.shape == (3,)
        assert current.origin.shape == (3,)


@g.pytest.mark.parametrize("height", [3.0, -3.0])
@g.pytest.mark.parametrize("hole", [False, True])
def test_extrude_circle(height, hole):
    g.pytest.importorskip("mapbox_earcut")
    path = g.trimesh.path.creation.circle(radius=2)
    if hole:
        # A 2:1 radius ratio creates collinear cap vertices in Earcut.
        path += g.trimesh.path.creation.circle(radius=0.75)
    polygon = path.polygons_full[0]
    assert len(polygon.interiors) == int(hole)
    mesh = path.extrude(height).to_mesh()
    assert mesh.is_watertight
    assert mesh.is_winding_consistent
    assert mesh.is_volume
    assert mesh.nondegenerate_faces().all()
    assert g.np.isclose(mesh.volume, polygon.area * abs(height))
    assert g.np.allclose(mesh.bounds[:, :2], g.np.array(polygon.bounds).reshape(2, 2))
    assert g.np.allclose(mesh.bounds[:, 2], sorted([0.0, height]))


def test_extrude_degen():
    # don't error on degenerate triangle
    # validate=True should remove the degenerate triangle
    # on creation of the mesh
    coords = g.np.array([[0, 0], [0, 0], [0, 1], [1, 0]])
    mesh = g.trimesh.creation.extrude_triangulation(
        vertices=coords, faces=[[0, 1, 2], [0, 2, 3]], height=1, validate=True
    )
    assert mesh.is_watertight


def test_extrude_mid_plane():
    # check to make sure a mid-plane extrusion
    # is actually being done correctly.
    from shapely.geometry import Point

    for tf in g.random_transforms(100):
        # extrude a cylinder with a random transform
        m = g.trimesh.primitives.Extrusion(
            polygon=Point([0, 0]).buffer(1.0), height=10.0, transform=tf, mid_plane=True
        )

        # the mesh center of mass should be independent
        # of rotation and exactly at the translation
        center = m.to_mesh().center_mass
        translate = tf[:3, 3]
        assert g.np.allclose(translate, center)


@g.pytest.mark.parametrize("mid_plane", [False, True])
@g.pytest.mark.parametrize("height", [10.0, -10.0])
def test_extrude_obb(height, mid_plane):
    # a rectangle that isn't centered at the origin
    polygon = g.Polygon([[1, 2], [4, 2], [4, 7], [1, 7]])
    for matrix in g.random_transforms(10):
        e = g.trimesh.primitives.Extrusion(
            polygon=polygon, height=height, transform=matrix, mid_plane=mid_plane
        )
        # where should the center of the extrusion be
        center = [[2.5, 4.5, 0.0 if mid_plane else height / 2.0]]
        center = g.trimesh.transform_points(center, matrix)[0]

        # buffering should grow the same solid from the same center
        for distance in [0.0, 0.5, -0.5]:
            b = e.buffer(distance) if distance else e
            assert g.np.allclose(b.center_mass, center)

            # in the OBB frame the vertices should *exactly* fill the extents
            box = b.bounding_box_oriented.primitive
            points = g.trimesh.transform_points(
                b.vertices, g.np.linalg.inv(box.transform)
            )
            half = box.extents / 2.0
            assert g.np.allclose([points.min(axis=0), points.max(axis=0)], [-half, half])
            expected = g.np.add([3, 5, 10], 2 * distance)
            assert g.np.allclose(g.np.sort(box.extents), expected)


if __name__ == "__main__":
    test_extrusion()
