try:
    from . import generic as g
except BaseException:
    import generic as g

from io import BytesIO

from trimesh import voxel as v
from trimesh.exchange import binvox
from trimesh.voxel import runlength as rl


class BinvoxTest(g.unittest.TestCase):
    def test_load_save_invariance(self):
        np = g.np
        n = 4
        dense = g.random((n,) * 3) > 0.8
        dense[0, 0, 0] = dense[-1, -1, -1] = 1  # ensure extent test works
        shape = dense.shape
        rl_data = rl.dense_to_rle(dense.flatten(), dtype=np.uint8)
        translate = np.array([2, 5, 10], dtype=np.float32)
        scale = 5.0
        base = binvox.voxel_from_binvox(
            rl_data, shape, translate, scale, axis_order="xzy"
        )
        s = scale / (n - 1)
        np.testing.assert_equal(
            base.transform,
            np.array([[s, 0, 0, 2], [0, s, 0, 5], [0, 0, s, 10], [0, 0, 0, 1]]),
        )
        dense = dense.transpose((0, 2, 1))
        bound_min = translate - 0.5 * s
        bound_max = translate + scale + 0.5 * s
        np.testing.assert_allclose(base.bounds, [bound_min, bound_max])
        np.testing.assert_equal(base.encoding.dense, dense)

        if binvox.binvox_encoder is None:
            g.log.warning("No binvox encoder found, skipping binvox export tests")
            return

        file_obj = BytesIO(binvox.export_binvox(base))
        file_obj.seek(0)
        loaded = binvox.load_binvox(file_obj)
        np.testing.assert_equal(loaded.encoding.dense, base.encoding.dense)
        self.assertTrue(isinstance(base, v.VoxelGrid))
        self.assertTrue(isinstance(loaded, v.VoxelGrid))
        np.testing.assert_equal(base.transform, loaded.transform)
        np.testing.assert_equal(base.shape, loaded.shape)

    def test_reflected_grid(self):
        np = g.np
        dense = np.zeros((4, 4, 4), dtype=bool)
        dense[0, 2, 1] = dense[2, 0, 3] = True
        transform = np.diag([-2.0, 2.0, -2.0, 1.0])
        transform[:3, 3] = [5, 7, 11]
        grid = v.VoxelGrid(dense, transform=transform)
        loaded = binvox.load_binvox(BytesIO(binvox.export_binvox(grid)))
        assert set(map(tuple, loaded.points)) == {(5, 11, 9), (1, 7, 5)}
        np.testing.assert_array_equal(grid.translation, [5, 7, 11])

    def test_shape_like(self):
        # a non-cubic grid catches any axis mixed up by `axis_order`
        np = g.np
        expected = g.random((2, 3, 4)) > 0.5
        stored = {"xyz": expected, "xzy": expected.transpose((0, 2, 1))}
        for shape in ((2, 3, 4), [2, 3, 4], np.array([2, 3, 4])):
            header = binvox.binvox_header(shape, (0, 0, 0), 1)
            assert header.splitlines()[2] == "dim 2 3 4"
            for axis_order, data in stored.items():
                rle = rl.dense_to_rle(data.ravel(), dtype=np.uint8)
                voxel = binvox.voxel_from_binvox(rle, shape, axis_order=axis_order)
                assert np.array_equal(voxel.encoding.dense, expected)

        # a non-cubic grid of cube voxels should roundtrip without padding
        transform = g.trimesh.transformations.scale_and_translate(0.5, [1, 2, 3])
        base = v.VoxelGrid(expected, transform)
        loaded = binvox.load_binvox(BytesIO(binvox.export_binvox(base)))
        assert loaded.shape == base.shape
        assert np.allclose(loaded.transform, base.transform)
        assert np.array_equal(loaded.encoding.dense, expected)


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    g.unittest.main()
