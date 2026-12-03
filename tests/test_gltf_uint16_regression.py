def test_normalized_uint16_color(tmp_path):
    import base64
    import json

    import numpy as np

    import trimesh

    # One triangle with COLOR_0 as normalized UNSIGNED_SHORT (Blender's default export).
    # 14146 / 65535 = 0.2159 -> expected 0.2159 * 255 = 55 as uint8.
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4")
    colors = np.array([[65535, 14146, 0, 65535]] * 3, dtype="<u2")
    blob = positions.tobytes() + colors.tobytes()
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}}]}],
        "buffers": [
            {
                "byteLength": len(blob),
                "uri": "data:application/octet-stream;base64,"
                + base64.b64encode(blob).decode(),
            }
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 24},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0, 0, 0],
                "max": [1, 1, 0],
            },
            {
                "bufferView": 1,
                "componentType": 5123,
                "normalized": True,
                "count": 3,
                "type": "VEC4",
            },
        ],
    }
    path = tmp_path / "triangle.gltf"
    path.write_text(json.dumps(gltf))
    mesh = next(iter(trimesh.load(path, force="scene").geometry.values()))
    np.testing.assert_array_equal(mesh.visual.vertex_colors[0], [255, 55, 0, 255])
