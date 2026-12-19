try:
    from . import generic as g
except BaseException:
    import generic as g

from unittest import mock


class UnwrapTest(g.unittest.TestCase):
    def test_image(self):
        try:
            import xatlas  # noqa
        except BaseException:
            g.log.info("not testing unwrap as no `xatlas`")
            return
        a = g.get_mesh("bunny.ply", force="mesh")

        u = a.unwrap()
        assert u.visual.uv.shape == (len(u.vertices), 2)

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
