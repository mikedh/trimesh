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

    def test_inertial(self):
        from xml.etree import ElementTree

        from trimesh.exchange import urdf

        # two separate pieces in millimeters, neither at the origin
        mesh = g.trimesh.creation.box(bounds=[[1, 2, 3], [101, 22, 13]])
        mesh += g.trimesh.creation.box(bounds=[[-300, 0, 0], [-250, 40, 60]])
        mesh.density = 3.0
        for scale in (1.0, 0.001):
            with g.TemporaryDirectory() as directory:
                output = g.os.path.join(directory, "robot")
                urdf.export_urdf(mesh, output, scale=scale)
                links = ElementTree.parse(g.os.path.join(output, "robot.urdf"))
                mass = 0.0
                for link in links.findall("link"):
                    # the exported values have to match the geometry they are for
                    name = link.find("visual/geometry/mesh").attrib["filename"]
                    piece = g.trimesh.load_mesh(g.os.path.join(output, name))
                    piece.apply_scale(scale)
                    inertial = link.find("inertial")
                    piece_mass = float(inertial.find("mass").attrib["value"])
                    piece.density = piece_mass / piece.volume
                    mass += piece_mass

                    origin = inertial.find("origin").attrib["xyz"].split()
                    g.np.testing.assert_allclose(
                        g.np.array(origin, dtype=float), piece.center_mass, rtol=1e-5
                    )
                    tensor = inertial.find("inertia").attrib
                    g.np.testing.assert_allclose(
                        [
                            float(tensor[k])
                            for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
                        ],
                        piece.moment_inertia[g.np.triu_indices(3)],
                        atol=0.02 * piece.moment_inertia.max(),
                    )
                assert g.np.isclose(mass, mesh.mass, rtol=0.02)


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    g.unittest.main()
