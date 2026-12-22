try:
    from . import generic as g
except BaseException:
    import generic as g


class DecompositionTest(g.unittest.TestCase):
    def test_convex_decomposition(self):
        # every hull is a convex volume within the default 64 vertices. VHACD
        # itself (either binding) can also emit a hull that is exactly flat
        if not (g.has_trimkit or g.trimesh.util.has_module("vhacdx")):
            return
        options = {"maxConvexHulls": 4, "maxNumVerticesPerCH": 16}
        for name in ["quadknot.obj", "featuretype.STL"]:
            mesh = g.get_mesh(name)
            # the defaults, then the documented VHACD names on either backend
            plain = mesh.convex_decomposition(**options)
            for hulls, hull_count, vertex_count in (
                (mesh.convex_decomposition(), 64, 64),
                (plain, 4, 16),
            ):
                assert 1 < len(hulls) <= hull_count
                for hull in hulls:
                    assert len(hull.vertices) <= vertex_count
                    if hull.extents.min() > 0.0:
                        assert hull.is_volume
                        assert hull.is_convex
            if not g.has_trimkit:
                continue
            # an option `trimkit` doesn't take is named in a warning
            # and changes nothing about the hulls
            with g.pytest.warns(UserWarning, match="shrinkWrap"):
                ignored = mesh.convex_decomposition(shrinkWrap=False, **options)
            assert len(ignored) == len(plain)
            for a, b in zip(ignored, plain):
                assert g.np.array_equal(a.vertices, b.vertices)
                assert g.np.array_equal(a.faces, b.faces)


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    g.unittest.main()
