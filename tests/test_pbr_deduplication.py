import copy
import io
import pickle
from itertools import combinations

import numpy as np
import pytest
from PIL import Image

import trimesh
from trimesh.visual.material import PBRMaterial


def roundtrip(materials):
    scene = trimesh.Scene()
    for index, material in enumerate(materials):
        mesh = trimesh.creation.box()
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=np.zeros((len(mesh.vertices), 2)), material=material
        )
        scene.add_geometry(mesh, geom_name=f"piece{index}")
    data = scene.export(file_type="glb")
    return trimesh.load_scene(io.BytesIO(data), file_type="glb", process=False)


@pytest.mark.parametrize(
    "left,right",
    [("roughnessFactor", "metallicFactor"), ("normalTexture", "occlusionTexture")],
)
def test_material_slots_survive_glb_export(left, right):
    value = Image.new("RGB", (2, 3), "white") if left.endswith("Texture") else 0.25
    scene = roundtrip([PBRMaterial(**{left: value}), PBRMaterial(**{right: value})])
    for index, (present, absent) in enumerate([(left, right), (right, left)]):
        material = scene.geometry[f"piece{index}"].visual.material
        assert getattr(material, present) is not None
        assert getattr(material, absent) is None


@pytest.mark.parametrize("kind", ["dimensions", "palette", "transparency"])
def test_texture_appearance_survives_glb_export(kind):
    if kind == "dimensions":
        images = [Image.new("RGB", size, "blue") for size in [(2, 3), (3, 2)]]
    elif kind == "palette":
        images = [Image.new("P", (2, 2)), Image.new("P", (2, 2))]
        for image, rgb in zip(images, [[255, 0, 0], [0, 255, 0]]):
            image.putpalette(rgb)
    else:
        images = [Image.new("RGB", (2, 2), "red") for _ in range(2)]
        images[1].info["transparency"] = (255, 0, 0)

    scene = roundtrip([PBRMaterial(baseColorTexture=image) for image in images])
    for index, expected in enumerate(images):
        actual = scene.geometry[f"piece{index}"].visual.material.baseColorTexture
        assert actual.size == expected.size
        assert actual.convert("RGBA").tobytes() == expected.convert("RGBA").tobytes()


def test_equivalent_materials_still_share_an_index():
    first = PBRMaterial(metallicFactor=0.2, roughnessFactor=0.8)
    second = PBRMaterial()
    second.roughnessFactor = first.roughnessFactor
    second.metallicFactor = first.metallicFactor
    assert hash(first) == hash(second)
    scene = roundtrip([first, second])
    assert (
        scene.geometry["piece0"].visual.material
        is scene.geometry["piece1"].visual.material
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("metallicFactor", 0.0),
        ("roughnessFactor", 0.0),
        ("alphaCutoff", 0.0),
        ("doubleSided", False),
    ],
)
def test_optional_scalar_storage(field, value):
    material = PBRMaterial(doubleSided=None)
    empty = hash(material)
    setattr(material, field, value)
    assert type(getattr(material, field)) is type(value)
    assert getattr(material, field) == value
    assert hash(material) != empty

    duplicate = material.copy()
    assert hash(duplicate) == hash(material)
    setattr(material, field, None)
    assert getattr(material, field) is None
    assert hash(material) == empty
    assert getattr(duplicate, field) == value
    setattr(material, field, value)
    assert hash(material) == hash(duplicate)


def test_numeric_constructor_matches_setters():
    inputs = {
        "metallicFactor": "-0.0",
        "roughnessFactor": 0.25,
        "alphaCutoff": "0.5",
        "doubleSided": 0,
    }
    for count in range(len(inputs) + 1):
        for names in combinations(inputs, count):
            fields = {"doubleSided": None, **{k: inputs[k] for k in names}}
            built = PBRMaterial(**fields)
            edited = PBRMaterial(doubleSided=None)
            for key, value in fields.items():
                setattr(edited, key, value)
            assert hash(built) == hash(edited)
            assert all(getattr(built, k) == getattr(edited, k) for k in inputs)


def test_hash_tracks_in_place_edits():
    image = Image.new("RGB", (2, 3), "white")
    material = PBRMaterial(baseColorTexture=image, baseColorFactor=[1, 2, 3, 255])
    duplicate = material.copy()
    initial = hash(duplicate)
    assert hash(material) == initial
    rgb = material.baseColorFactor[:3]
    image.putpixel((0, 0), (255, 0, 0))
    changed = hash(material)
    assert changed != initial
    rgb[0] = 5
    assert hash(material) != changed
    assert hash(duplicate) == initial


class _TaggedMaterial(PBRMaterial):
    __slots__ = ("tag",)


def test_pickle_subclass_and_independent_materials():
    first = _TaggedMaterial()
    first.tag = "first"
    first.source = "asset"
    second = PBRMaterial()
    textured = PBRMaterial(baseColorTexture=Image.new("RGB", (2, 2)))
    first, second, textured = pickle.loads(pickle.dumps((first, second, textured)))

    assert (first.tag, first.source) == ("first", "asset")
    first.metallicFactor = 0.25
    first.name = "changed"
    assert second.name is None
    assert second.metallicFactor is None
    assert textured.metallicFactor is None


def test_subclass_setters_see_fields_in_constructor_order():
    observed = []

    class ObservingMaterial(PBRMaterial):
        @PBRMaterial.emissiveFactor.setter
        def emissiveFactor(self, value):
            observed.append(self.doubleSided)
            PBRMaterial.emissiveFactor.fset(self, value)

    material = ObservingMaterial()
    assert observed == [None]
    assert material.doubleSided is False


@pytest.mark.parametrize("serialize", [False, True])
def test_shallow_copy_shares_material_fields(serialize):
    original = PBRMaterial()
    shallow = copy.copy(original)
    if serialize:
        original, shallow = pickle.loads(pickle.dumps((original, shallow)))
    original.metallicFactor = 0.25
    assert shallow.metallicFactor == 0.25
    shallow.metallicFactor = 0.75
    assert original.metallicFactor == 0.75
    shallow.metallicFactor = None
    assert original.metallicFactor is None
    assert PBRMaterial().metallicFactor is None


def test_field_order_after_edits():
    texture = Image.new("RGB", (2, 2))
    material = PBRMaterial(name="paint", occlusionTexture=texture, alphaCutoff=0.5)
    material.alphaCutoff = None
    material.doubleSided = None
    material.metallicFactor = 0.0
    expected = PBRMaterial(
        metallicFactor=0.0, occlusionTexture=texture, name="paint", doubleSided=None
    )
    assert hash(material) == hash(expected)
    assert material.occlusionTexture is texture
    material.metallicFactor = None
    material.name = None
    assert hash(material) == hash(PBRMaterial(occlusionTexture=texture, doubleSided=None))


def test_load_datastore_material():
    from trimesh.visual.material import _MaterialField

    data = trimesh.caching.DataStore()
    data["scalars"] = [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    name = _MaterialField()
    name.value = "paint"
    data.data["name"] = name
    material = PBRMaterial.__new__(PBRMaterial)
    material._data = data

    restored = pickle.loads(pickle.dumps(material))
    expected = PBRMaterial(name="paint", metallicFactor=0.0, doubleSided=None)
    assert restored.metallicFactor == 0.0
    assert restored.doubleSided is None
    assert hash(restored) == hash(expected)


def test_load_legacy_material():
    # Older pickles contain a sparse dict of constructor arguments.
    old = PBRMaterial.__new__(PBRMaterial)
    old._data = {"metallicFactor": 0.0, "name": "metal"}
    restored = pickle.loads(pickle.dumps(old))
    expected = PBRMaterial(metallicFactor=0.0, name="metal", doubleSided=None)
    assert restored.doubleSided is None
    assert restored.metallicFactor == 0.0
    assert hash(restored) == hash(expected)
