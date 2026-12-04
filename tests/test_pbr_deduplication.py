import io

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
