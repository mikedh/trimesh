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

    def test_minball_support(self):
        # the minimum sphere is often supported by fewer than
        # `d + 1` points, so its center is not a voronoi vertex
        points = g.np.vstack(
            [
                [[5.0, 0, 0], [-5.0, 0, 0]],
                g.np.random.default_rng(0).uniform(-1, 1, (50, 3)),
            ]
        )
        C, R = g.trimesh.nsphere.minimum_nsphere(points)
        assert g.np.allclose(R, 5.0)
        assert g.np.allclose(C, 0.0)

        # cospherical points in a cap, the minimum sphere is not through all of them
        x = g.np.sqrt(0.75)
        cap = g.np.array(
            [[x, 0, 0.5], [-x / 2, 0.75, 0.5], [-x / 2, -0.75, 0.5], [0, 0, 1]]
        )
        C, R = g.trimesh.nsphere.minimum_nsphere(cap)
        assert g.np.allclose(C, [0, 0, 0.5]) and g.np.allclose(R, x)

        # flat elongated clouds make the gram system ill conditioned, the
        # sphere returned must still contain every point
        with g.RandomSeed() as r:
            for extent in [(3000, 1, 3000), (1000, 2, 1000)]:
                for _i in range(20):
                    points = (r.random((200, 3)) - 0.5) * extent
                    C, R = g.trimesh.nsphere.minimum_nsphere(points)
                    assert g.np.linalg.norm(points - C, axis=1).max() < R * (1 + 1e-9)

        def brute(points):
            # smallest sphere through any 2 to d + 1 points that
            # contains every point, checked by exhaustive search
            d = points.shape[1]
            best = g.np.inf
            for size in range(2, d + 2):
                for idx in g.itertools.combinations(range(len(points)), size):
                    sub = points[list(idx)]
                    edges = sub[1:] - sub[0]
                    try:
                        w = g.np.linalg.solve(edges @ edges.T, (edges**2).sum(axis=1) / 2)
                    except g.np.linalg.LinAlgError:
                        continue
                    center = sub[0] + w @ edges
                    radius = g.np.linalg.norm(points - center, axis=1).max()
                    best = min(best, radius)
            return best

        with g.RandomSeed() as r:
            for d in [2, 3]:
                for _i in range(5):
                    points = r.normal(size=(12, d)) * [3, 1, 0.5][:d]
                    C, R = g.trimesh.nsphere.minimum_nsphere(points)
                    assert abs(R - brute(points)) < 1e-8
                    assert abs(g.np.linalg.norm(points - C, axis=1).max() - R) < 1e-8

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
