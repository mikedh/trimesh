import numpy as np
import pytest

import trimesh
from trimesh.exchange.export import scene_to_dict


@pytest.fixture
def triangle_scene():
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], process=False
    )
    return trimesh.Scene({"triangle": mesh}, metadata={"marker": "scene metadata"})


def _assert_export(scene, exported, include_metadata, use_base64):
    assert ("metadata" in exported) == include_metadata
    if include_metadata:
        assert exported["metadata"] == scene.metadata
    geometry = exported["geometry"]["triangle"]
    assert geometry["file_type"] == ("dict64" if use_base64 else "dict")
    assert isinstance(geometry["data"]["vertices"], dict if use_base64 else list)
    restored = trimesh.load_scene(exported)
    np.testing.assert_array_equal(
        restored.geometry["triangle"].triangles, scene.geometry["triangle"].triangles
    )
    np.testing.assert_array_equal(restored.bounds, scene.bounds)
    assert scene.metadata == {"marker": "scene metadata"}


@pytest.mark.parametrize("include_metadata", [False, True])
@pytest.mark.parametrize("use_base64", [False, True])
def test_scene_dict_export_keywords(triangle_scene, include_metadata, use_base64):
    exported = triangle_scene.export(
        file_type="dict", include_metadata=include_metadata, use_base64=use_base64
    )
    _assert_export(triangle_scene, exported, include_metadata, use_base64)


def test_scene_dict_export_defaults(triangle_scene):
    exported = triangle_scene.export(file_type="dict")
    _assert_export(triangle_scene, exported, include_metadata=True, use_base64=False)


def test_scene_dict64_export_defaults(triangle_scene):
    exported = triangle_scene.export(file_type="dict64")
    _assert_export(triangle_scene, exported, include_metadata=True, use_base64=True)


def test_scene_to_dict_direct_keyword_control(triangle_scene):
    exported = scene_to_dict(triangle_scene, include_metadata=False, use_base64=False)
    _assert_export(triangle_scene, exported, include_metadata=False, use_base64=False)
