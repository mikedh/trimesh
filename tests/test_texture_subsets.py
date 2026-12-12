import io

import numpy as np
import pytest

import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals


def _mesh(with_uv=True, with_attributes=True):
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 2, 0], [0, 2, 1]],
        faces=[[0, 1, 2], [0, 2, 3], [3, 4, 5]],
        process=False,
    )
    uv = np.arange(12, dtype=float).reshape(6, 2) / 12 if with_uv else None
    mesh.visual = TextureVisuals(
        uv=uv,
        material=PBRMaterial(
            name="subset", baseColorFactor=[255, 255, 255, 255], metallicFactor=0.0
        ),
    )
    if with_attributes:
        mesh.visual.vertex_attributes["color"] = np.array(
            [
                [255, 0, 0, 255],
                [0, 255, 0, 255],
                [0, 0, 255, 255],
                [64, 128, 255, 255],
                [128, 64, 0, 255],
                [255, 128, 64, 255],
            ],
            dtype=np.uint8,
        )
        mesh.visual.vertex_attributes["temperature"] = np.arange(6, dtype=np.float32)
    return mesh


def _assert_geometry_and_uv(source, subset, face_index, copy_material):
    np.testing.assert_array_equal(subset.triangles, source.triangles[face_index])
    expected_vertices = set(map(tuple, source.triangles[face_index].reshape(-1, 3)))
    assert set(map(tuple, subset.vertices)) == expected_vertices
    assert len(subset.vertices) == len(expected_vertices)
    lookup = {tuple(vertex): index for index, vertex in enumerate(source.vertices)}
    source_indices = np.array([lookup[tuple(vertex)] for vertex in subset.vertices])
    if source.visual.uv is None:
        assert subset.visual.uv is None
    else:
        np.testing.assert_array_equal(subset.visual.uv, source.visual.uv[source_indices])
        assert not np.shares_memory(subset.visual.uv, source.visual.uv)
    if copy_material:
        assert subset.visual.material is not source.visual.material
    else:
        assert subset.visual.material is source.visual.material
    return source_indices


@pytest.mark.parametrize("copy_material", [True, False])
@pytest.mark.parametrize("with_uv", [True, False])
@pytest.mark.parametrize("face_index", [[2], [1, 2], [True, False, True]])
def test_vertex_subset_keeps_attributes(face_index, with_uv, copy_material):
    source = _mesh(with_uv=with_uv)
    original = {
        key: value.copy() for key, value in source.visual.vertex_attributes.items()
    }
    subset = source.submesh([face_index], repair=False, copy_material=copy_material)[0]
    indices = _assert_geometry_and_uv(source, subset, face_index, copy_material)
    for key in ("color", "temperature"):
        values = subset.visual.vertex_attributes[key]
        np.testing.assert_array_equal(values, original[key][indices])
        assert values.dtype == original[key].dtype
        assert not np.shares_memory(values, source.visual.vertex_attributes[key])
        values[0] = 0
        np.testing.assert_array_equal(source.visual.vertex_attributes[key], original[key])


@pytest.mark.parametrize("copy_material", [True, False])
def test_vertex_subset_glb_round_trip(copy_material):
    mesh = _mesh()
    colors = mesh.visual.vertex_attributes["color"].copy()
    encoded = trimesh.Scene(mesh).export(file_type="glb")
    scene = trimesh.load_scene(io.BytesIO(encoded), file_type="glb", process=False)
    source = next(iter(scene.geometry.values()))
    np.testing.assert_array_equal(source.visual.vertex_attributes["color"], colors)
    subset = source.submesh([[2]], repair=False, copy_material=copy_material)[0]
    indices = _assert_geometry_and_uv(source, subset, [2], copy_material)
    np.testing.assert_array_equal(
        subset.visual.vertex_attributes["color"], colors[indices]
    )
    encoded_subset = trimesh.Scene(subset).export(file_type="glb")
    reloaded_scene = trimesh.load_scene(
        io.BytesIO(encoded_subset), file_type="glb", process=False
    )
    reloaded = next(iter(reloaded_scene.geometry.values()))
    np.testing.assert_array_equal(
        reloaded.visual.vertex_attributes["color"],
        subset.visual.vertex_attributes["color"],
    )
    np.testing.assert_array_equal(reloaded.triangles, subset.triangles)
    np.testing.assert_allclose(reloaded.visual.uv, subset.visual.uv)


@pytest.mark.parametrize("copy_material", [True, False])
@pytest.mark.parametrize("with_uv", [True, False])
def test_vertex_subset_without_extra_attributes(copy_material, with_uv):
    source = _mesh(with_uv=with_uv, with_attributes=False)
    subset = source.submesh([[2]], repair=False, copy_material=copy_material)[0]
    _assert_geometry_and_uv(source, subset, [2], copy_material)
    assert set(subset.visual.vertex_attributes) == set(source.visual.vertex_attributes)
