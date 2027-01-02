try:
    from . import generic as g
except BaseException:
    import generic as g


@g.pytest.mark.parametrize("encoding", ["ascii", "binary"])
@g.pytest.mark.parametrize("existing_uv_attributes", [False, True])
@g.pytest.mark.parametrize("include_attributes", [False, True])
def test_uv_export_preserves_attributes(
    encoding, existing_uv_attributes, include_attributes
):
    mesh = g.trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        faces=[[0, 1, 2]],
        visual=g.trimesh.visual.TextureVisuals(uv=[[0, 0], [1, 0], [0, 1]]),
        process=False,
    )
    mesh.vertex_attributes["custom"] = g.np.arange(3)
    if existing_uv_attributes:
        mesh.vertex_attributes.update(s=g.np.full(3, 2.0), t=g.np.full(3, 3.0))
    original = mesh.vertex_attributes.copy()
    snapshots = {key: value.copy() for key, value in original.items()}

    data = mesh.export(
        file_type="ply", encoding=encoding, include_attributes=include_attributes
    )
    assert mesh.vertex_attributes.keys() == original.keys()
    for key, value in original.items():
        assert mesh.vertex_attributes[key] is value
        g.np.testing.assert_array_equal(value, snapshots[key])

    loaded = g.trimesh.load_mesh(g.io.BytesIO(data), file_type="ply", process=False)
    g.np.testing.assert_array_equal(loaded.vertices, mesh.vertices)
    g.np.testing.assert_array_equal(loaded.faces, mesh.faces)
    if include_attributes:
        g.np.testing.assert_array_equal(loaded.visual.uv, mesh.visual.uv)
        raw = loaded.metadata["_ply_raw"]["vertex"]["data"]
        g.np.testing.assert_array_equal(raw["custom"].reshape(-1), original["custom"])
    else:
        assert loaded.visual.kind is None


def test_load_preserves_vertex_normals():
    # regression for #2390: force="mesh" and load_mesh go through
    # Scene.to_mesh and util.concatenate, which dropped loaded normals
    mesh = g.trimesh.creation.icosphere()
    normals = g.trimesh.util.unitize(mesh.vertices + [0.0, 0.0, 1.0])
    mesh.vertex_normals = normals

    with g.TemporaryDirectory() as d:
        path = g.os.path.join(d, "normals.ply")
        mesh.export(path)

        default = g.trimesh.load(path)
        forced = g.trimesh.load(path, force="mesh")
        loaded = g.trimesh.load_mesh(path)
        for result in (default, forced, loaded):
            assert isinstance(result, g.trimesh.Trimesh)
            assert result.vertices.shape == mesh.vertices.shape
            assert g.np.allclose(result.vertex_normals, normals)

        # a mesh without explicit normals roundtrips consistently too
        plain = g.trimesh.creation.icosphere()
        plain_path = g.os.path.join(d, "plain.ply")
        plain.export(plain_path)
        expected = g.trimesh.load(plain_path).vertex_normals
        assert g.np.allclose(
            g.trimesh.load(plain_path, force="mesh").vertex_normals, expected
        )
        assert g.np.allclose(g.trimesh.load_mesh(plain_path).vertex_normals, expected)


class PlyTest(g.unittest.TestCase):
    def test_ply_dtype(self):
        # make sure all ply dtype strings are valid dtypes
        dtypes = g.trimesh.exchange.ply._dtypes
        for d in dtypes.values():
            # will raise if dtype string not valid
            g.np.dtype(d)

    def test_multi(self):
        # check to make sure we don't throw away perfectly good vertex colors
        m = g.get_mesh("multi.ply")

        assert len(m.vertex_attributes["color"]) == len(m.vertices)
        assert len(m.visual.uv) == len(m.vertices)

    def test_ply(self):
        m = g.get_mesh("machinist.XAML")

        assert m.visual.kind == "face"
        assert g.np.ptp(m.visual.face_colors, axis=0).max() > 0

        export = m.export(file_type="ply")
        reconstructed = g.roundtrip(export, file_type="ply")

        assert reconstructed.visual.kind == "face"

        assert g.np.allclose(reconstructed.visual.face_colors, m.visual.face_colors)

        m = g.get_mesh("reference.ply")

        assert m.visual.kind == "vertex"
        assert g.np.ptp(m.visual.vertex_colors, axis=0).max() > 0

        export = m.export(file_type="ply")
        reconstructed = g.roundtrip(export, file_type="ply")
        assert reconstructed.visual.kind == "vertex"

        assert g.np.allclose(reconstructed.visual.vertex_colors, m.visual.vertex_colors)

    def test_points(self):
        # Test reading point clouds from PLY files

        m = g.get_mesh("points_ascii.ply")
        assert isinstance(m, g.trimesh.PointCloud)
        assert m.vertices.shape == (5, 3)

        m = g.get_mesh("points_bin.ply")
        assert m.vertices.shape == (5, 3)
        assert isinstance(m, g.trimesh.PointCloud)

        m = g.get_mesh("points_emptyface.ply")
        assert m.vertices.shape == (1024, 3)
        assert isinstance(m, g.trimesh.PointCloud)

    def test_list_properties(self):
        """
        Test reading point clouds with the following metadata:
        - lists of differing length
        - multiple list properties
        - single-element properties that come after list properties
        """
        m = g.get_mesh("points_ascii_with_lists.ply")

        point_list = m.metadata["_ply_raw"]["point_list"]["data"]
        assert g.np.array_equal(
            point_list["point_indices1"][0], g.np.array([10, 11, 12], dtype=g.np.uint32)
        )
        assert g.np.array_equal(
            point_list["point_indices1"][1], g.np.array([10, 11], dtype=g.np.uint32)
        )
        assert g.np.array_equal(
            point_list["point_indices2"][0], g.np.array([13, 14], dtype=g.np.uint32)
        )
        assert g.np.array_equal(
            point_list["point_indices2"][1], g.np.array([12, 13, 14], dtype=g.np.uint32)
        )
        assert g.np.array_equal(
            point_list["some_float"], g.np.array([1.1, 2.2], dtype=g.np.float32)
        )

    def test_vertex_attributes(self):
        """
        Test writing vertex attributes to a ply, by reading them back and asserting the
        written attributes array matches
        """

        m = g.get_mesh("box.STL")
        test_1d_attribute = g.np.copy(m.vertices[:, 0])
        test_nd_attribute = g.np.copy(m.vertices)
        m.vertex_attributes["test_1d_attribute"] = test_1d_attribute
        m.vertex_attributes["test_nd_attribute"] = test_nd_attribute

        export = m.export(file_type="ply")
        reconstructed = g.roundtrip(export, file_type="ply")

        vertex_attributes = reconstructed.metadata["_ply_raw"]["vertex"]["data"]
        result_1d = vertex_attributes["test_1d_attribute"]
        result_nd = vertex_attributes["test_nd_attribute"]["f1"]

        g.np.testing.assert_almost_equal(result_1d, test_1d_attribute)
        g.np.testing.assert_almost_equal(result_nd, test_nd_attribute)

    def test_face_attributes(self):
        # Test writing face attributes to a ply, by reading
        # them back and asserting the written attributes array matches

        for encoding in ["binary", "ascii"]:
            for dt in [g.np.float32, g.np.float64]:
                m = g.get_mesh("box.STL")
                test_1d_attribute = g.np.copy(m.face_angles[:, 0])
                test_nd_attribute = g.np.copy(m.face_angles)
                m.face_attributes["test_1d_attribute"] = test_1d_attribute.astype(dt)
                m.face_attributes["test_nd_attribute"] = test_nd_attribute.astype(dt)

                export = m.export(
                    file_type="ply", include_attributes=True, encoding=encoding
                )
                reconstructed = g.roundtrip(export, file_type="ply", process=False)

                face_attributes = reconstructed.metadata["_ply_raw"]["face"]["data"]
                result_1d = face_attributes["test_1d_attribute"]
                if encoding == "binary":
                    # only binary format allows this
                    result_nd = face_attributes["test_nd_attribute"]["f1"]
                else:
                    result_nd = face_attributes["test_nd_attribute"]

                g.np.testing.assert_almost_equal(result_1d, test_1d_attribute)
                g.np.testing.assert_almost_equal(result_nd, test_nd_attribute)

                no_attr = m.export(file_type="ply", include_attributes=False)
                assert len(no_attr) < len(export)

    def test_cases(self):
        a = g.get_mesh("featuretype.STL")
        b = g.get_mesh("featuretype.ply")
        assert a.faces.shape == b.faces.shape

        # has mixed quads and triangles
        m = g.get_mesh("suzanne.ply")
        assert len(m.faces) > 0

    def test_ascii_color(self):
        mesh = g.trimesh.creation.box()
        en = g.roundtrip(mesh.export(file_type="ply", encoding="ascii"), file_type="ply")
        assert en.visual.kind is None

        color = [255, 0, 0, 255]
        mesh.visual.vertex_colors = color

        # try exporting and reloading raw
        eb = g.roundtrip(mesh.export(file_type="ply"), file_type="ply")

        assert g.np.allclose(eb.visual.vertex_colors[0], color)
        assert eb.visual.kind == "vertex"

        ea = g.roundtrip(mesh.export(file_type="ply", encoding="ascii"), file_type="ply")
        assert g.np.allclose(ea.visual.vertex_colors, color)
        assert ea.visual.kind == "vertex"

        # a unique color per face so any dropped or reordered color fails
        mesh = g.trimesh.creation.box()
        face_colors = g.np.arange(len(mesh.faces) * 4, dtype=g.np.uint8).reshape((-1, 4))
        mesh.visual.face_colors = face_colors
        ef = g.roundtrip(
            mesh.export(file_type="ply", encoding="ascii"), file_type="ply", process=False
        )
        assert ef.visual.kind == "face"
        assert g.np.array_equal(ef.faces, mesh.faces)
        assert g.np.array_equal(ef.visual.face_colors, face_colors)

    def test_polygon_face_colors(self):
        # face colors of quads and mixed polygons should
        # follow the faces they are triangulated into
        header = (
            "ply\nformat ascii 1.0\nelement vertex 6\n"
            + "property float x\nproperty float y\nproperty float z\n"
            + "element face 2\nproperty list uchar int vertex_indices\n"
            + "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            + "end_header\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n2 0 0\n2 1 0\n"
        )
        for faces in ("4 0 1 2 3\n4 1 4 5 2\n", "4 0 1 2 3\n3 1 4 5\n"):
            red, green = faces.split("\n")[:2]
            text = f"{header}{red} 255 0 0\n{green} 0 255 0\n"
            m = g.trimesh.load(g.io.BytesIO(text.encode()), file_type="ply")
            assert len(m.visual.face_colors) == len(m.faces)
            # every red triangle is in the first quad
            red = (m.visual.face_colors[:, :3] == [255, 0, 0]).all(axis=1)
            assert g.np.isin(m.faces[red], [0, 1, 2, 3]).all()
            assert g.np.isclose(m.area_faces[red].sum(), 1.0)

    def test_empty_or_pointcloud(self):
        # demo files to check
        empty_files = [
            "ply_empty_ascii.ply",
            "ply_empty_bin.ply",
            "ply_empty_header.ply",
            "ply_points_ascii.ply",
            "ply_points_bin.ply",
        ]

        for empty_file in empty_files:
            e = g.get_mesh("emptyIO/" + empty_file)
            if "empty" in empty_file:
                # result should be an empty scene
                try:
                    e.export(file_type="ply")
                except BaseException:
                    continue
                raise ValueError("should not export empty")
            elif "points" in empty_file:
                # create export
                export = e.export(file_type="ply")
                reconstructed = g.roundtrip(export, file_type="ply")

                # result should be a point cloud instance
                assert isinstance(e, g.trimesh.PointCloud)
                assert hasattr(e, "vertices")
                # point cloud export should contain vertices
                assert isinstance(reconstructed, g.trimesh.PointCloud)
                assert hasattr(reconstructed, "vertices")

    def test_blender_uv(self):
        # test texture coordinate loading for Blender exported ply files
        mesh_names = []

        # test texture coordinate loading for simple triangulated
        # Blender-export
        mesh_names.append("cube_blender_uv.ply")

        # same mesh but re-exported from meshlab as binary ply (and with
        # changed header)
        mesh_names.append("cube_blender_uv_meshlab.ply")

        # test texture coordinate loading for mesh with mixed quads and
        # triangles
        mesh_names.append("suzanne.ply")

        for mesh_name in mesh_names:
            m = g.get_mesh(mesh_name)
            assert hasattr(m, "visual") and hasattr(m.visual, "uv")
            assert m.visual.uv.shape[0] == m.vertices.shape[0]

    def test_uv_export(self):
        m = g.get_mesh("fuze.ply")
        assert hasattr(m, "visual") and hasattr(m.visual, "uv")
        assert m.visual.uv.shape[0] == m.vertices.shape[0]

        # create empty file to export to

        with g.TemporaryDirectory() as D:
            name = g.os.path.join(D, "file.ply")

            # export should contain the uv data
            m.export(name)
            m2 = g.trimesh.load(name)

        assert hasattr(m2, "visual") and hasattr(m2.visual, "uv")
        assert g.np.allclose(m.visual.uv, m2.visual.uv)

    def test_fix_texture(self):
        # test loading of face indices when uv-coordinates are also contained
        m1 = g.get_mesh("plane.ply")
        m2 = g.get_mesh("plane_tri.ply")
        assert m1.faces.shape == (2, 3)
        assert m2.faces.shape == (2, 3)

    def test_texturefile(self):
        # try loading a PLY with texture
        m = g.get_mesh("fuze.ply")
        # run the checks to make sure fuze has the
        # correct number of vertices and has texture loaded
        g.check_fuze(m)

    def test_skip_texturefile(self):
        # not loading the texture should produce a trivial texture
        m_tex = g.get_mesh("fuze.ply")
        m_tex_size = m_tex.visual.material.image.size

        m_notex = g.get_mesh("fuze.ply", skip_materials=True)
        m_notex_size = m_notex.visual.material.image.size

        assert m_tex_size != m_notex_size

    def test_metadata(self):
        mesh = g.get_mesh("metadata.ply")

        assert (
            g.np.array([[12], [90]])
            == mesh.metadata["_ply_raw"]["face"]["data"]["face_type"]
        ).all()

    def test_point_uv(self):
        # points with UV coordinates
        # TODO shouldn't they be saved as a vertex attribute or something
        s = g.get_mesh("point_uv.ply.zip")
        p = next(iter(s.geometry.values()))
        assert p.vertices.shape == (1000, 3)

    def test_property_before_element(self):
        # a PLY header with a property line before any element declaration used
        # to reference an unset local and raise an UnboundLocalError; it should
        # be reported as a plain ValueError like the other malformed headers
        bad = b"ply\nformat ascii 1.0\nproperty float x\nend_header\n"
        with self.assertRaises(ValueError):
            g.trimesh.load(g.io.BytesIO(bad), file_type="ply")


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    g.unittest.main()
