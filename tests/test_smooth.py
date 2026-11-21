try:
    from . import generic as g
except BaseException:
    import generic as g


class SmoothTest(g.unittest.TestCase):
    def test_smooth(self):
        m = g.get_mesh("chair_model.obj", force="mesh")
        s = m.smooth_shaded

        ori = g.np.hstack((m.visual.uv, m.vertices))
        check = g.np.hstack((s.visual.uv, s.vertices))

        tree = g.spatial.cKDTree(ori)
        distances, _index = tree.query(check, k=1)
        assert distances.max() < 1e-8

        # g.texture_equal(m, s)

    def test_smooth_crease_reconnect(self):
        # a folded sheet with a sharp central crease whose angle
        # falls below the smoothing threshold at the far ends:
        # the sides are reconnected through the smooth ends but
        # the crease vertex at the origin must still be split
        n = g.np
        x, y = n.meshgrid(n.arange(-2, 3.0), n.arange(-6, 7.0), indexing="ij")
        z = 3 * n.maximum(x, 0) * n.exp(-y * y / 4)
        a = (n.arange(4)[:, None] * 13 + n.arange(12)).ravel()
        f = n.vstack([n.c_[a, a + 13, a + 14], n.c_[a, a + 14, a + 1]])
        m = g.trimesh.Trimesh(n.c_[x.ravel(), y.ravel(), z.ravel()], f, process=False)
        s = g.trimesh.graph.smooth_shade(m, angle=n.radians(40), facet_minarea=None)
        # exactly two coincident vertices at the origin, one per side
        assert (n.linalg.norm(s.vertices, axis=1) < 1e-8).sum() == 2
        # and their normals point to either side of the crease
        origin = n.linalg.norm(s.vertices, axis=1) < 1e-8
        assert n.ptp(s.vertex_normals[origin], axis=0).max() > 0.5


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    g.unittest.main()
