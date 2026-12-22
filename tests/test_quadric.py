try:
    from . import generic as g
except BaseException:
    import generic as g


def test_quadric_simplification():
    if not (g.has_trimkit or g.trimesh.util.has_module("fast_simplification")):
        return

    m = g.get_mesh("rabbit.obj")
    assert len(m.faces) > 600

    # the faces asked for, and a surface that stays within an output
    # edge of the input both ways: the symmetric Hausdorff distance
    for kwargs, count in [
        ({"percent": 0.5}, len(m.faces) // 2),
        ({"face_count": 200}, 200),
        ({"face_count": 60}, 60),
    ]:
        a = m.simplify_quadric_decimation(**kwargs)
        assert len(a.faces) == count
        hausdorff = max(
            g.np.abs(g.trimesh.proximity.signed_distance(m, a.vertices)).max(),
            g.np.abs(g.trimesh.proximity.signed_distance(a, m.vertices)).max(),
        )
        assert hausdorff <= a.edges_unique_length.mean()

    # see if aggression does anything, which `trimkit` ignores with a warning
    with g.warnings.catch_warnings(record=True) as caught:
        g.warnings.simplefilter("always")
        a = m.simplify_quadric_decimation(percent=0.25, aggression=5)
    assert len(a.faces) > 0
    assert any("aggression" in str(w.message) for w in caught) == g.has_trimkit


def test_scene_skips_small_meshes():
    if not g.trimesh.util.has_module("fast_simplification"):
        return

    big = g.trimesh.creation.icosphere(subdivisions=4)
    small = g.trimesh.creation.icosphere(subdivisions=2)
    scene = g.trimesh.Scene({"big": big, "small": small})

    # the small mesh is already under the target so it should be left alone
    scene.simplify_quadric_decimation(face_count=1000)
    assert len(scene.geometry["big"].faces) == 1000
    assert len(scene.geometry["small"].faces) == len(small.faces)

    # a mesh with exactly the target face count is also left alone
    scene.simplify_quadric_decimation(face_count=1000)
    assert len(scene.geometry["big"].faces) == 1000


if __name__ == "__main__":
    test_quadric_simplification()
