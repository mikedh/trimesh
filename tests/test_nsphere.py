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

    def test_isnsphere(self):
        # make sure created spheres are uv sphere
        m = g.trimesh.creation.uv_sphere()
        # move the mesh around for funsies
        m.apply_translation(g.random(3))
        m.apply_transform(next(g.random_transforms(1, translate=0.0)))
        # all vertices should be on nsphere
        assert g.trimesh.nsphere.is_nsphere(m.vertices)

    def test_minball_one_or_two_points(self):
        cases = [
            ([[2, -3]], [2, -3], 0.0),
            ([[1, 2, 3], [1, 2, 3]], [1, 2, 3], 0.0),
            ([[2, -3], [8, 5]], [5, 1], 5.0),
            ([[1, 2, 3], [3, 6, 7]], [2, 4, 5], 3.0),
        ]
        for points, expected_center, expected_radius in cases:
            vertices = g.np.asarray(points)
            inputs = [points, vertices]
            if vertices.shape[1] == 3:
                inputs.append(g.trimesh.points.PointCloud(vertices))
            for obj in inputs:
                center, radius = g.trimesh.nsphere.minimum_nsphere(obj)
                g.np.testing.assert_allclose(center, expected_center)
                g.np.testing.assert_allclose(radius, expected_radius)


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    g.unittest.main()
