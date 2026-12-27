"""
Load all the meshes we can get our hands on and check things, stuff.
"""

try:
    from . import generic as g
except BaseException:
    import generic as g


class OFFTests(g.unittest.TestCase):
    def test_comment(self):
        # see if we survive comments
        file_name = "comments.off"
        m = g.get_mesh(file_name, process=False)
        assert m.is_volume
        assert m.vertices.shape == (8, 3)
        assert m.faces.shape == (12, 3)

        with open(g.os.path.join(g.dir_models, file_name)) as f:
            lines = [line.split("#", 1)[0].strip() for line in str.splitlines(f.read())]
        lines = [line.split() for line in lines if "OFF" not in line and len(line) > 0]
        vertices = g.np.array(lines[1:9], dtype=g.np.float64)
        assert g.np.allclose(vertices, m.vertices)

    def test_whitespace(self):
        file_name = "whitespace.off"
        m = g.get_mesh(file_name, process=False)
        assert m.is_volume
        assert m.vertices.shape == (8, 3)
        assert m.faces.shape == (12, 3)

        with open(g.os.path.join(g.dir_models, file_name)) as f:
            lines = [line.split("#", 1)[0].strip() for line in str.splitlines(f.read())]
        lines = [line.split() for line in lines if "OFF" not in line and len(line) > 0]

    def test_corpus(self):
        g.get_mesh("off.zip")

    def test_colors(self):
        # COFF vertex colors and OFF face colors used to be dropped
        coff = (
            b"COFF\n3 1 0\n" +
            b"0 0 0 1 0 0 1\n1 0 0 0 1 0 0.5\n0 1 0 0 0 1 1\n" +
            b"3 0 1 2\n"
        )
        m = g.trimesh.load(g.io.BytesIO(coff), file_type="off", process=False)
        assert g.np.array_equal(
            m.visual.vertex_colors,
            [[255, 0, 0, 255], [0, 255, 0, 128], [0, 0, 255, 255]],
        )

        off = (
            b"OFF\n4 1 0\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n" +
            b"4 0 1 2 3 255 0 0\n"
        )
        m = g.trimesh.load(g.io.BytesIO(off), file_type="off", process=False)
        assert g.np.array_equal(
            m.visual.face_colors, [[255, 0, 0, 255], [255, 0, 0, 255]]
        )

    def test_missing_count_line(self):
        # an OFF file with only the header (and no vertex/face count line) used
        # to raise an IndexError from splits[0]; it should be a clean ValueError
        for data in (b"OFF\n", b"OFF", b"COFF\n", b"OFF\n5"):
            with self.assertRaises(ValueError):
                g.trimesh.load(g.io.BytesIO(data), file_type="off")

    def test_out_of_range_face_index(self):
        # a face referencing a vertex index that doesn't exist used to raise a
        # cryptic IndexError later on, and a negative index silently loaded a
        # wrong mesh; both should be a clean ValueError
        for data in (
            b"OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 9\n",
            b"OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 -1\n",
        ):
            with self.assertRaises(ValueError):
                g.trimesh.load(g.io.BytesIO(data), file_type="off")

        # a valid file with in-range indices still loads fine
        ok = g.trimesh.load(
            g.io.BytesIO(b"OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"),
            file_type="off",
        )
        assert ok.faces.shape == (1, 3)


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    g.unittest.main()
