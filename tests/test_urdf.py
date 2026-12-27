try:
    from . import generic as g
except BaseException:
    import generic as g


class URDFTest(g.unittest.TestCase):
    """
    Test to make sure we can convert trimesh objects
    to pyglet objects for rendering.
    """

    def test_export(self):
        # not imported to trimesh by __init__
        # so we don't have a pyglet import attempt
        # unless we explicitly ask for it (like during
        # a viewer show() call)
        from trimesh.exchange import urdf

        mesh = g.get_mesh("featuretype.STL")

        out_dir = g.tempfile.mkdtemp()

        urdf.export_urdf(mesh=mesh, directory=out_dir)

        # make sure it wrote something
        files = g.os.listdir(out_dir)
        assert len(files) > 0

        # remove temporary directory
        g.shutil.rmtree(out_dir)

    def test_scale(self):
        from xml.etree import ElementTree

        from trimesh.exchange import urdf

        # the same bar in millimeters and in meters, with the same mass
        bar = g.trimesh.creation.box(extents=[100, 20, 10])
        meters = g.trimesh.creation.box(extents=[0.1, 0.02, 0.01])
        meters.density = bar.mass / meters.volume

        with g.TemporaryDirectory() as directory:
            urdf.export_urdf(bar, g.os.path.join(directory, "bar"), scale=0.001)
            root = ElementTree.parse(g.os.path.join(directory, "bar", "bar.urdf"))

        inertia = root.find(".//inertia").attrib
        diagonal = [float(inertia[k]) for k in ("ixx", "iyy", "izz")]
        assert g.np.allclose(diagonal, meters.moment_inertia.diagonal(), rtol=0.01)


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    g.unittest.main()
