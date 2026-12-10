try:
    from . import generic as g
except BaseException:
    import generic as g


class NSphereTest(g.unittest.TestCase):
    def test_minball(self):
        # how close do we need to be
        tol_fit = 1e-2

        # get some assorted mesh geometries to test performance
        # and a perfect sphere mesh to test the degenerate case
        for m in g.np.append(list(g.get_meshes(5)), g.trimesh.primitives.Sphere()):
            s = m.bounding_sphere
            R_check = ((m.vertices - s.primitive.center) ** 2).sum(axis=1).max() ** 0.5

            assert len(s.primitive.center) == 3
            assert s.primitive.radius > 0.0
            assert abs(s.primitive.radius - R_check) < tol_fit
            assert s.volume > (m.volume - tol_fit)

        # check minimum n-sphere for points in 2, 3, 4 dimensions
        # draw inside the block: `g.random` gave every iteration the same
        # cloud so this fit one sphere five times per dimension
        with g.RandomSeed() as r:
            for d in [2, 3, 4]:
                for _i in range(5):
                    points = r.random((100, d))
                    C, R = g.trimesh.nsphere.minimum_nsphere(points)
                    R_check = ((points - C) ** 2).sum(axis=1).max() ** 0.5
                    assert len(C) == d
                    assert R > 0.0
                    assert abs(R - R_check) < g.tol.merge

    def test_issue_2741(self):
        from trimesh.nsphere import minimum_nsphere

        # Create a set of 3d points located inside a sphere of radius 5,
        # with exactly two points ON the sphere
        rng = g.np.random.default_rng(0)
        # so that the norm of each point is <5
        inner = rng.uniform(-1, 1, size=(500, 3)) * [4.0, 1.5, 1.0]
        points = g.np.vstack([[[5.0, 0, 0], [-5.0, 0, 0]], inner])

        # 2 points
        _center, radius = minimum_nsphere(points)
        assert g.np.isclose(radius, g.np.linalg.norm(points, axis=1).max())

        # 3 points
        points = g.np.vstack([[0, 5.0, 0], points])
        _center, radius = minimum_nsphere(points)
        assert g.np.isclose(radius, g.np.linalg.norm(points, axis=1).max())

        # 4 points (not on a common plane)
        points = g.np.vstack([[0, 0, -5.0], points])
        _center, radius = minimum_nsphere(points)
        assert g.np.isclose(radius, g.np.linalg.norm(points, axis=1).max())

    def test_truth(self):
        # radius and center from https://github.com/hbf/miniball
        truth = g.data["nsphere"]
        cases = [
            (
                e["file"],
                g.np.vstack([m.vertices for m in g.get_scene(e["file"]).dump()]),
                e,
            )
            for e in truth["models"]
        ] + [(e["name"], g.np.array(e["points"]), e) for e in truth["synthetic"]]

        for name, points, entry in cases:
            center, radius = g.trimesh.nsphere.minimum_nsphere(points)
            # the ball holds every point and is no bigger than the true smallest ball
            farthest = g.np.linalg.norm(points - center, axis=1).max()
            assert farthest <= radius + 1e-12 * g.np.abs(points).max(), name
            assert abs(radius - entry["radius"]) <= 1e-9 * entry["radius"], name

    def test_isnsphere(self):
        # make sure created spheres are uv sphere
        m = g.trimesh.creation.uv_sphere()
        # move the mesh around for funsies
        m.apply_translation(g.random(3))
        m.apply_transform(next(g.random_transforms(1, translate=0.0)))
        # all vertices should be on nsphere
        assert g.trimesh.nsphere.is_nsphere(m.vertices)


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    g.unittest.main()
