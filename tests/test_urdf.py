from unittest.mock import patch
from xml.etree import ElementTree

try:
    from . import generic as g
except BaseException:
    import generic as g


class URDFTest(g.unittest.TestCase):
    """
    Test to make sure we can convert trimesh objects
    to pyglet objects for rendering.
    """

    def test_inertial_frames(self):
        from trimesh.exchange import urdf

        pieces = [
            g.trimesh.creation.box(extents=[2, 2, 2]),
            g.trimesh.creation.box(extents=[2, 4, 6]),
        ]
        pieces[0].apply_translation([1, 2, 3])
        pieces[1].apply_translation([-4, 2, 1])
        mesh = g.trimesh.util.concatenate(pieces)
        mesh.density = 3.0

        with g.TemporaryDirectory() as directory:
            output = g.os.path.join(directory, "robot")
            with patch.object(mesh, "convex_decomposition", return_value=pieces):
                urdf.export_urdf(mesh, output)
            root = ElementTree.parse(g.os.path.join(output, "robot.urdf")).getroot()
            assert len(root.findall("link")) == len(pieces)

            for link in root.findall("link"):
                filename = link.find("visual/geometry/mesh").attrib["filename"]
                geometry = g.trimesh.load_mesh(g.os.path.join(output, filename))
                geometry.density = mesh.density
                inertial = link.find("inertial")
                origin = g.np.fromstring(inertial.find("origin").attrib["xyz"], sep=" ")
                g.np.testing.assert_allclose(origin, geometry.center_mass, atol=1e-12)
                assert float(inertial.find("mass").attrib["value"]) == geometry.mass

                entries = inertial.find("inertia").attrib
                tensor = g.np.array(
                    [
                        [entries["ixx"], entries["ixy"], entries["ixz"]],
                        [entries["ixy"], entries["iyy"], entries["iyz"]],
                        [entries["ixz"], entries["iyz"], entries["izz"]],
                    ],
                    dtype=g.np.float64,
                )
                g.np.testing.assert_allclose(
                    tensor, geometry.moment_inertia, rtol=1e-12, atol=1e-12
                )

    def test_massless_inertial_frame(self):
        from trimesh.exchange import urdf

        mesh = g.trimesh.creation.box()
        mesh.apply_translation([1, 2, 3])
        pieces = [mesh.copy(), g.trimesh.creation.box(extents=[1, 1, 0])]
        with g.TemporaryDirectory() as directory:
            output = g.os.path.join(directory, "robot")
            with patch.object(mesh, "convex_decomposition", return_value=pieces):
                urdf.export_urdf(mesh, output)
            root = ElementTree.parse(g.os.path.join(output, "robot.urdf")).getroot()
            inertial = root.findall("link")[-1].find("inertial")
            origin = g.np.fromstring(inertial.find("origin").attrib["xyz"], sep=" ")
            g.np.testing.assert_array_equal(origin, g.np.zeros(3))
            assert float(inertial.find("mass").attrib["value"]) == 0.0
            assert all(
                float(value) == 0 for value in inertial.find("inertia").attrib.values()
            )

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
