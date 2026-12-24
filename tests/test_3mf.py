import zipfile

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


def test_body_name_collision():
    scene = g.trimesh.Scene()
    for i in range(2):
        parent = f"Bracket({i + 1})"
        scene.graph.update(frame_to=parent, translation=[10 * i, 0, 0])
        scene.add_geometry(
            g.trimesh.creation.box(extents=[i + 1] * 3),
            geom_name=f"Body{i + 1}",
            node_name=f"part{i + 1}",
            parent_node_name=parent,
        )

    loaded = g.trimesh.load_scene(
        g.io.BytesIO(scene.export(file_type="3mf")), file_type="3mf"
    )
    parts = sorted(loaded.dump(), key=lambda mesh: mesh.centroid[0])
    assert g.np.allclose([m.centroid for m in parts], [[0, 0, 0], [10, 0, 0]])
    assert g.np.allclose([m.volume for m in parts], [1, 8])
    assert len(loaded.geometry) == 2


def test_root_model_path():
    # the root model part is named by `_rels/.rels` and part names
    # are case-insensitive so a renamed mixed-case root must load
    m = g.trimesh.creation.box()
    archive = {
        k: v.read()
        for k, v in g.trimesh.util.decompress(
            g.trimesh.util.wrap_as_stream(m.export(file_type="3mf")), file_type="zip"
        ).items()
    }
    archive["3D/Part.MODEL"] = archive.pop("3D/3dmodel.model")
    archive["_rels/.rels"] = archive["_rels/.rels"].replace(
        b"/3D/3dmodel.model", b"/3d/part.model"
    )
    s = g.trimesh.load_scene(
        g.trimesh.util.wrap_as_stream(g.trimesh.util.compress(archive)),
        file_type="3mf",
    )
    assert g.np.array_equal(s.triangles, m.triangles)

    lower = {k.lower(): g.io.BytesIO(v) for k, v in archive.items()}
    assert g.trimesh.exchange.threemf.root_model_path(lower) == "3d/part.model"
    # without relationships fall back to the spec default name
    lower.pop("_rels/.rels")
    assert g.trimesh.exchange.threemf.root_model_path(lower) == "3d/3dmodel.model"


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

    # slicers like Bambu and Orca name parts with spaces and mixed case
    name = "3D/Objects/Sub Part_1.model"
    path = f'p:path="/{name}"'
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
    archive = g.trimesh.util.compress({"3D/3dmodel.model": root, name: sub})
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

    # components are a tree: a cycle on itself or back to the root
    # never reaches a mesh so the file must be rejected
    for cycle in ('objectid="4"', 'p:path="/3D/3dmodel.model" objectid="3"'):
        cyclic = sub.replace("</components>", f"<component {cycle}/></components>")
        archive = g.trimesh.util.compress({"3D/3dmodel.model": root, name: cyclic})
        try:
            g.trimesh.load_scene(g.trimesh.util.wrap_as_stream(archive), file_type="3mf")
        except ValueError as E:
            assert "cycle" in str(E)
            continue
        raise AssertionError(f"cyclic component {cycle} loaded")


def test_metadata():
    from lxml import etree

    # existing test models carry standard 3MF metadata
    feat = g.get_mesh("featuretype.3MF")
    assert feat.metadata["Title"] == "featuretype"
    assert feat.metadata["Designer"] == "mikedh"

    xpm = g.get_mesh("P_XPM_0331_01.3mf")
    assert xpm.metadata["Description"] == "3MF Test Case - Do not modify"
    assert "3MF Consortium" in xpm.metadata["Copyright"]

    # valid core 3MF keys round-trip; unknown keys and invalid types are skipped
    valid = {
        "Title": "Bracket & Mount <v2>",
        "Designer": "Jane Doe",
        "Description": "Test part",
        "LicenseTerms": "MIT",
        "CreationDate": "2026-10-22",
        "ModificationDate": "2026-11-24",
        "Application": "trimesh",
    }
    scene = g.trimesh.Scene(g.trimesh.creation.box())
    scene.metadata.update(valid)
    scene.metadata.update(
        {"CustomKey": "ignored", "Rating": None, "Copyright": 123, "file_name": "a.3mf"}
    )
    blob = scene.export(file_type="3mf")

    with zipfile.ZipFile(g.io.BytesIO(blob)) as z:
        root = etree.fromstring(z.read("3D/3dmodel.model"))
    tags = [etree.QName(c).localname for c in root]
    meta_els = [c for c in root if etree.QName(c).localname == "metadata"]
    assert {el.attrib["name"]: el.text for el in meta_els} == valid
    assert max(i for i, t in enumerate(tags) if t == "metadata") < tags.index("resources")

    reloaded = g.trimesh.load(
        file_obj=g.trimesh.util.wrap_as_stream(blob), file_type="3mf"
    )
    assert all(reloaded.metadata[k] == v for k, v in valid.items())
    assert all(
        k not in reloaded.metadata
        for k in ("CustomKey", "Rating", "Copyright", "file_name")
    )
    assert reloaded.metadata["units"] == "millimeter"

    # single Trimesh export preserves its metadata
    mesh = g.trimesh.creation.box()
    mesh.metadata.update({"Designer": "Jane Doe", "LicenseTerms": "CC-BY-4.0"})
    reloaded_mesh = g.trimesh.load(
        file_obj=g.trimesh.util.wrap_as_stream(mesh.export(file_type="3mf")),
        file_type="3mf",
    )
    assert reloaded_mesh.metadata["Designer"] == "Jane Doe"
    assert reloaded_mesh.metadata["LicenseTerms"] == "CC-BY-4.0"

    # object-level metadatagroup entries and non-standard names must not pollute metadata
    xml = b"""<?xml version="1.0" encoding="utf-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <metadata name="Title">outer</metadata>
  <metadata name="file_name">spoofed.3mf</metadata>
  <resources><object id="1" type="model">
    <metadatagroup><metadata name="Title">inner</metadata>
    <metadata name="Designer">inner</metadata></metadatagroup>
    <mesh><vertices>
      <vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/>
    </vertices><triangles><triangle v1="0" v2="1" v3="2"/></triangles></mesh>
  </object></resources><build><item objectid="1"/></build>
</model>"""
    buf = g.io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("3D/3dmodel.model", xml)
    buf.seek(0)
    loaded = g.trimesh.load(file_obj=buf, file_type="3mf")
    assert loaded.metadata["Title"] == "outer"
    assert "file_name" not in loaded.metadata
    assert "Designer" not in loaded.metadata


def test_export_references():
    # every `objectid` has to reference an object defined earlier in the file
    box = g.trimesh.creation.box()
    scene = g.trimesh.Scene()
    scene.graph.update(frame_to="assembly", translation=[10, 0, 0])
    scene.graph.update(frame_from="assembly", frame_to="sub", translation=[0, 10, 0])
    scene.add_geometry(box, node_name="part", parent_node_name="sub")
    # only actual cameras should be skipped, not parts named like one
    scene.add_geometry(box, node_name="camera_mount")
    # nodes without any geometry below them can't be exported
    scene.graph.update(frame_to="empty")
    scene.graph.update(frame_from="empty", frame_to="empty_child")
    assert scene.camera is not None
    assert len(scene.lights) > 0

    blob = scene.export(file_type="3mf")
    with zipfile.ZipFile(g.io.BytesIO(blob)) as z:
        root = g.trimesh.exchange.threemf.etree.fromstring(z.read("3D/3dmodel.model"))

    defined = set()
    for e in root.iter("{*}object", "{*}component", "{*}item"):
        if e.tag.endswith("object"):
            # an object is only defined once its element is closed
            assert all(c.attrib["objectid"] in defined for c in e.iter("{*}component"))
            defined.add(e.attrib["id"])
        elif e.tag.endswith("item"):
            assert e.attrib["objectid"] in defined
    assert len(root.findall("{*}build/{*}item")) == 2

    loaded = g.trimesh.load_scene(g.io.BytesIO(blob), file_type="3mf")
    assert len(loaded.graph.nodes_geometry) == 2
    assert g.np.allclose(loaded.bounds, scene.bounds)


def test_repeated_partnumber():
    # copies of the same object can have the same `partnumber`
    scene = g.trimesh.Scene()
    scene.geometry["bolt"] = g.trimesh.creation.box()
    for i in range(3):
        scene.graph.update(
            frame_to=f"bolt_{i}", geometry="bolt", translation=[i * 5, 0, 0]
        )
    archive = {
        k: v.read()
        for k, v in g.trimesh.util.decompress(
            g.io.BytesIO(scene.export(file_type="3mf")), file_type="zip"
        ).items()
    }
    model = archive["3D/3dmodel.model"]
    for i in range(3):
        model = model.replace(f'partnumber="bolt_{i}"'.encode(), b'partnumber="M3"')
    assert model.count(b'partnumber="M3"') == 3
    archive["3D/3dmodel.model"] = model

    loaded = g.trimesh.load_scene(
        g.io.BytesIO(g.trimesh.util.compress(archive)), file_type="3mf"
    )
    assert len(loaded.geometry) == 1
    assert len(loaded.graph.nodes_geometry) == 3
    assert "M3" in loaded.graph.nodes_geometry
    assert g.np.allclose(loaded.bounds, scene.bounds)


def test_export_units():
    def roundtrip(mesh):
        return g.trimesh.load_scene(
            g.io.BytesIO(mesh.export(file_type="3mf")), file_type="3mf"
        )

    # units with a 3MF name should be written without altering vertices
    for units, name in [
        (None, "millimeter"),
        ("mm", "millimeter"),
        ("inches", "inch"),
        ("0.01 * meters", "centimeter"),
        ("not a unit", "millimeter"),
    ]:
        m = g.trimesh.creation.box(extents=[1, 2, 3])
        if units is not None:
            m.units = units
        r = roundtrip(m)
        assert r.units == name
        assert g.np.allclose(r.extents, [1, 2, 3])

    # units which 3MF doesn't support should be converted
    m = g.trimesh.creation.box(extents=[1, 2, 3])
    m.units = "yards"
    r = roundtrip(m)
    assert r.units == "millimeter"
    assert g.np.allclose(r.extents, [914.4, 1828.8, 2743.2])
    # shouldn't have altered the original
    assert m.units == "yards"
    assert g.np.allclose(m.extents, [1, 2, 3])


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    g.unittest.main()
