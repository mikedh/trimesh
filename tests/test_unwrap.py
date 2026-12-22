try:
    from . import generic as g
except BaseException:
    import generic as g

from unittest import mock


class UnwrapTest(g.unittest.TestCase):
    def test_image(self):
        # the same triangles in the same order, with UVs packed into the unit
        # square as charts that never overlap and never fold: charts may be
        # mirrored whole but every triangle in one has the same winding. xatlas
        # (either binding) may pack the very smallest triangles to zero UV area
        if not (g.has_trimkit or g.trimesh.util.has_module("xatlas")):
            g.log.info("not testing unwrap as no `trimkit` or `xatlas`")
            return
        for name in ["bunny.ply", "featuretype.STL"]:
            a = g.get_mesh(name, force="mesh")
            u = a.unwrap()
            uv = u.visual.uv
            assert uv.shape == (len(u.vertices), 2)
            assert g.np.array_equal(u.vertices[u.faces], a.triangles)
            assert (uv >= 0.0).all() and (uv <= 1.0).all()

            corners = uv[u.faces]
            first_edge = corners[:, 1] - corners[:, 0]
            second_edge = corners[:, 2] - corners[:, 0]
            signed = (
                first_edge[:, 0] * second_edge[:, 1]
                - first_edge[:, 1] * second_edge[:, 0]
            ) / 2.0
            assert g.np.abs(signed).sum() <= 1.0
            # faces sharing a UV vertex are one chart
            charts = g.trimesh.graph.connected_component_labels(
                g.trimesh.graph.face_adjacency(u.faces), node_count=len(u.faces)
            )
            for chart in g.np.unique(charts):
                sign = g.np.sign(signed[charts == chart])
                assert len(set(sign[sign != 0])) <= 1

        checkerboard = g.np.kron([[1, 0] * 4, [0, 1] * 4] * 4, g.np.ones((10, 10)))
        try:
            from PIL import Image
        except BaseException:
            return

        image = Image.fromarray((checkerboard * 255).astype(g.np.uint8))
        u = a.unwrap(image=image)
        # make sure image was attached correctly
        assert u.visual.material.image.size == image.size

    def test_blender_unwrap(self):
        if not g.trimesh.interfaces.blender.exists:
            return
        m = g.get_mesh("rabbit.obj")
        blender = g.trimesh.interfaces.blender
        executable = blender._blender_executable
        # Windows installs are in `Program Files` so run blender from a path
        # with a space which has to be passed as a single argument
        with g.TemporaryDirectory() as root:
            spaced = g.os.path.join(root, "with space")
            g.os.symlink(executable, spaced)
            with mock.patch.object(blender, "_blender_executable", spaced):
                # TODO : verify this returns geometry!
                _todo = blender.unwrap(m)


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    g.unittest.main()
