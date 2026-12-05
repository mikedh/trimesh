try:
    from . import generic as g
except BaseException:
    import generic as g


def test_3MF():
    # an assembly with instancing
    s = g.get_mesh("counterXP.3MF")

    # should be 2 unique meshes
    assert len(s.geometry) == 2
    # should be 6 instances around the scene
    assert len(s.graph.nodes_geometry) == 6
    assert all(m.is_volume for m in s.geometry.values())

    # a single body 3MF assembly
    s = g.get_mesh("featuretype.3MF")
    # should be 2 unique meshes
    assert len(s.geometry) == 1
    # should be 6 instances around the scene
    assert len(s.graph.nodes_geometry) == 1


def test_units():
    # test our unit conversion function
    converter = g.trimesh.units.unit_conversion
    # these are the units listed in the 3MF spec as valid
    units = ["micron", "millimeter", "centimeter", "inch", "foot", "meter"]
    # check conversion factor for all valid 3MF units
    assert all(converter(u, "inches") > 1e-12 for u in units)


def test_more_units():
    # make sure that units survive down to the mesh
    s = g.trimesh.load_scene(g.os.path.join(g.dir_models, "featuretype.3MF"))
    m = next(iter(s.geometry.values()))
    assert m.units is not None, m.metadata


def test_kwargs():
    # check if kwargs are properly passed to geometries
    s = g.get_mesh("P_XPM_0331_01.3mf")
    assert all(len(v.vertices) == 4 for v in s.geometry.values())

    s = g.get_mesh("P_XPM_0331_01.3mf", process=False)
    assert all(len(v.vertices) == 5 for v in s.geometry.values())


def test_names():
    # check if two different objects with the same name are correctly
    # processed
    s = g.get_mesh("cube_and_sphere_same_name.3mf")
    assert len(s.geometry) == 2


def test_roundtrip():
    # test a scene round-tripped through the
    # 3MF exporter and importer

    for name, count in [("cycloidal.3DXML", 13), ("pyramids.3mf", 6), ("nested.glb", 3)]:
        s = g.get_mesh(name)
        assert len(s.geometry) == count

        # export and reload
        r = g.trimesh.load(
            file_obj=g.trimesh.util.wrap_as_stream(s.export(file_type="3mf")),
            file_type="3mf",
        )

        assert set(s.geometry.keys()) == set(r.geometry.keys()), (
            s.geometry.keys(),
            r.geometry.keys(),
        )
        assert g.np.allclose(s.bounds, r.bounds)
        assert g.np.isclose(s.area, r.area, rtol=1e-3)
        assert len(s.graph.nodes_geometry) == len(r.graph.nodes_geometry)

        if "3mf" in name.lower():
            # check partnumbers are preserved in the input 3mf files
            s_partnumbers = {e[1] for e in s.graph.to_edgelist()}
            r_partnumbers = {e[1] for e in r.graph.to_edgelist()}
            assert s_partnumbers == r_partnumbers, (s_partnumbers, r_partnumbers)


def test_component_path():
    # a component with a `path` references the object with the
    # matching `objectid` in that model file, not every mesh in it
    a = g.trimesh.creation.box()
    b = g.trimesh.creation.icosphere()
    c = g.trimesh.creation.cylinder(radius=1.0, height=1.0)

    def obj(index, m):
        v = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in m.vertices)
        t = "".join(f'<triangle v1="{i}" v2="{j}" v3="{k}"/>' for i, j, k in m.faces)
        return f"""<object id="{index}"><mesh>
            <vertices>{v}</vertices><triangles>{t}</triangles></mesh></object>"""

    def model(resources, build=""):
        return f"""<model
            xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
            xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">
            <resources>{resources}</resources><build>{build}</build></model>"""

    path = 'p:path="/3D/sub.model"'
    # `id="1"` in the root file is a different object than in `sub.model`
    root = model(
        obj(1, c)
        + f"""<object id="3"><components>
            <component {path} objectid="1"/>
            <component {path} objectid="2"/>
            <component {path} objectid="1" transform="1 0 0 0 1 0 0 0 1 5 0 0"/>
            <component {path} objectid="4"/>
            </components></object>""",
        '<item objectid="3"/><item objectid="1"/>',
    )
    # components in `sub.model` reference objects in `sub.model`
    sub = model(
        obj(1, a)
        + obj(2, b)
        + """<object id="4"><components>
            <component objectid="2" transform="1 0 0 0 1 0 0 0 1 10 0 0"/>
            </components></object>"""
    )
    archive = g.trimesh.util.compress({"3D/3dmodel.model": root, "3D/sub.model": sub})
    s = g.trimesh.load_scene(g.trimesh.util.wrap_as_stream(archive), file_type="3mf")

    # every geometry is exactly one source mesh, loaded once
    assert sorted(len(m.faces) for m in s.geometry.values()) == sorted(
        len(m.faces) for m in (a, b, c)
    )
    # the scene has exactly the triangles of every instance
    expected = [a, b, c, a.copy().apply_translation([5, 0, 0])]
    expected.append(b.copy().apply_translation([10, 0, 0]))
    rows = [
        t.reshape((-1, 9)).round(6)
        for t in (s.triangles, g.np.vstack([m.triangles for m in expected]))
    ]
    assert g.np.array_equal(*(r[g.np.lexsort(r.T)] for r in rows))


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    g.unittest.main()
