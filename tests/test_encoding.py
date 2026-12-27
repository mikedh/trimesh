try:
    from . import generic as g
except BaseException:
    import generic as g
enc = g.trimesh.voxel.encoding
rl = g.trimesh.voxel.runlength
np = g.np

shape = (10, 10, 10)
dense_data = g.random(shape) < 0.2
rle = enc.RunLengthEncoding.from_dense(dense_data.reshape((-1,)), dtype=bool).reshape(
    shape
)
brle = enc.BinaryRunLengthEncoding.from_dense(dense_data.reshape((-1,))).reshape(shape)
dense = enc.DenseEncoding(dense_data)
indices = np.column_stack(np.where(dense_data))
values = np.ones(shape=(indices.shape[0],), dtype=bool)
sparse = enc.SparseEncoding(indices, values, shape)

encodings = (
    dense,
    rle,
    brle,
    sparse,
)


class EncodingTest(g.unittest.TestCase):
    def _test_dense(self, encoding, data):
        np.testing.assert_equal(encoding.dense, data)

    def _test_rle(self, encoding, data):
        np.testing.assert_equal(encoding.run_length_data(), rl.dense_to_rle(data))

    def _test_brle(self, encoding, data):
        np.testing.assert_equal(encoding.binary_run_length_data(), rl.dense_to_brle(data))

    def _test_transpose(self, encoding, data, perm):
        encoding = encoding.transpose(perm)
        data = data.transpose(perm)
        self._test_dense(encoding, data)

    def _test_reshape(self, encoding, data, shape):
        encoding = encoding.reshape(shape)
        data = data.reshape(shape)
        self._test_dense(encoding, data)

    def _test_flat(self, encoding, data):
        self._test_dense(encoding.flat, data.reshape((-1,)))

    def _test_flipped(self, encoding, data, axes):
        if hasattr(axes, "__iter__"):
            for a in axes:
                data = np.flip(data, a)
        else:
            data = np.flip(data, axes)
        self._test_dense(encoding.flip(axes), data)

    def _test_composite(
        self,
        encoding,
        data,
        transpose=(0, 2, 1),
        reshape=(5, 2, -1),
        flatten=True,
        flip=(0, 2),
    ):
        def check():
            self._test_dense(encoding, data)

        if transpose is not None:
            encoding = encoding.transpose(transpose)
            data = data.transpose(transpose)
            check()
        if reshape is not None:
            encoding = encoding.reshape(reshape)
            data = data.reshape(reshape)
            check()
        if flip:
            encoding = encoding.flip(flip)
            if hasattr(flip, "__iter__"):
                for a in flip:
                    data = np.flip(data, a)
            else:
                data = np.flip(data, flip)
            check()
        if flatten:
            encoding = encoding.flat
            data = data.reshape((-1,))
            check()
        self._test_dense(encoding, data)
        self._test_rle(encoding, data)
        self._test_brle(encoding, data)

    def test_dense(self):
        for encoding in encodings:
            self._test_dense(encoding, dense_data)
            # a single index is gathered as a single value
            np.testing.assert_equal(encoding.gather_nd(indices[:1]), [True])

    def test_rle(self):
        for encoding in encodings:
            self._test_rle(encoding.flat, dense_data.reshape((-1,)))
        # narrow or non-binary values should sum the same as dense
        for dtype in (np.uint8, bool):
            encoding = enc.RunLengthEncoding(np.array([200, 2, 100, 3], np.uint8), dtype)
            assert encoding.sum == encoding.dense.sum()
        # factories should work with their default dtype
        flat = dense_data.reshape(-1)
        for cls in (enc.RunLengthEncoding, enc.BinaryRunLengthEncoding):
            self._test_dense(cls.from_rle(rl.dense_to_rle(flat)), flat)
            self._test_dense(cls.from_brle(rl.dense_to_brle(flat)), flat)

    def test_brle(self):
        for encoding in encodings:
            self._test_brle(encoding.flat, dense_data.reshape((-1,)))

    def test_flipped(self):
        axes = (
            0,
            1,
            2,
            (0,),
            (0, 1),
            (0, 2),
            (1, 2),
            (0, 1, 2),
        )
        for encoding in encodings:
            for ax in axes:
                self._test_flipped(encoding, dense_data, ax)
            self.assertTrue(encoding.flip((0, 0)) is encoding)
        # flat run length encodings reverse natively and keep their dtype
        flat = dense_data.reshape(-1)
        for data in (flat, ~flat):
            for encoding in (
                enc.RunLengthEncoding.from_dense(data, dtype=bool),
                enc.BinaryRunLengthEncoding.from_dense(data),
            ):
                flipped = encoding.flip(0).dense
                assert flipped.dtype == bool
                np.testing.assert_equal(flipped, data[::-1])

    def test_transpose(self):
        perms = (
            (0, 2, 1),
            (0, 1, 2),
            (2, 1, 0),
        )
        for encoding in encodings:
            for perm in perms:
                self._test_transpose(encoding, dense_data, perm)
            perm = (0, 2, 1)
            if not isinstance(encoding, enc.DenseEncoding):
                self.assertTrue(encoding.transpose(perm).transpose(perm) is encoding)

    def test_flat(self):
        for encoding in encodings:
            self._test_dense(encoding.flat, dense_data.reshape((-1,)))

    def test_reshape(self):
        # every shape numpy accepts: tuples, arrays, wildcards and bare integers
        shapes = (
            (10, 10, 10),
            (5, 20, 10),
            (50, 4, 5),
            (-1, 4, 5),
            (-1,),
            -1,
            np.int64(-1),
            np.array([50, -1, 5]),
        )
        for encoding in encodings:
            for shape in shapes:
                self._test_dense(encoding.reshape(shape), dense_data.reshape(shape))

    def test_composite(self):
        for encoding in encodings:
            self._test_composite(encoding, dense_data)

    def test_dense_stripped(self):
        base_shape = (5, 5, 5)
        dense = np.ones(base_shape, dtype=bool)
        padding = [[2, 2], [2, 2], [2, 2]]
        dense = np.pad(dense, padding, mode="constant")
        encoding = enc.DenseEncoding(dense)
        stripped, calculated_padding = encoding.stripped
        np.testing.assert_equal(calculated_padding, padding)
        np.testing.assert_equal(stripped.shape, base_shape)
        np.testing.assert_equal(stripped.dense, 1)
        # a binary run length encoding should strip the same as dense
        flat = enc.DenseEncoding(dense.reshape(-1))
        binary = enc.BinaryRunLengthEncoding.from_dense(flat.dense)
        np.testing.assert_equal(binary.stripped[1], flat.stripped[1])
        np.testing.assert_equal(binary.stripped[0].dense, flat.stripped[0].dense)

    def test_sparse_stripped(self):
        box = g.trimesh.primitives.Box()
        box.apply_translation([0.5, 0.5, 0.5])  # center at origin
        box.apply_scale(5)  # 0 -> 5
        expected_sparse_indices = np.array(box.vertices, dtype=int)
        box.apply_translation([2, 2, 2])  # 2 -> 7
        sparse = np.array(box.vertices, dtype=int)
        encoding = enc.SparseBinaryEncoding(sparse, shape=(9, 9, 9))
        stripped, calculated_padding = encoding.stripped
        np.testing.assert_equal(stripped.sparse_indices, expected_sparse_indices)
        np.testing.assert_equal(calculated_padding, 2 * np.ones((3, 2), dtype=int))

    def test_empty_stripped(self):
        res = 10
        encoding = enc.DenseEncoding(np.zeros((res,) * 3, dtype=bool))
        stripped, calculated_padding = encoding.stripped
        self.assertEqual(stripped.size, 0)
        np.testing.assert_equal(calculated_padding, [[0, res], [0, res], [0, res]])

    def test_is_empty(self):
        res = 10
        empty = np.zeros((res,), dtype=bool)
        not_empty = np.zeros((res,), dtype=bool)
        not_empty[[1, 2, 5, 6, 7]] = True
        self.assertTrue(enc.DenseEncoding(empty).is_empty)
        self.assertFalse(enc.DenseEncoding(not_empty).is_empty)

        for cls in (
            enc.SparseEncoding,
            enc.RunLengthEncoding,
            enc.BinaryRunLengthEncoding,
        ):
            self.assertTrue(cls.from_dense(empty).is_empty)
            self.assertFalse(cls.from_dense(not_empty).is_empty)

    def test_get_value_and_lazy_index_maps(self):
        arr = np.arange(24).reshape((2, 3, 4))
        dense_arr = enc.DenseEncoding(arr)
        sparse_arr = enc.SparseEncoding.from_dense(arr)
        rle_arr = enc.RunLengthEncoding.from_dense(arr.reshape(-1)).reshape(arr.shape)
        brle_arr = enc.BinaryRunLengthEncoding.from_dense(
            (arr % 2 == 1).reshape(-1)
        ).reshape(arr.shape)

        # Direct get_value on occupied and zero cells across all base encodings
        for encoding, expected in (
            (dense_arr, arr),
            (sparse_arr, arr),
            (rle_arr, arr),
            (brle_arr, arr % 2 == 1),
        ):
            for idx in ((0, 0, 0), (1, 2, 3), (0, 2, 1)):
                assert encoding.get_value(idx) == expected[idx]
            # Flattened 1D get_value (tuple, scalar, and 0-D ndarray index)
            flat = encoding.flat
            assert flat.get_value((5,)) == expected.reshape(-1)[5]
            assert flat.get_value(5) == expected.reshape(-1)[5]
            assert flat.get_value(np.array(5)) == expected.reshape(-1)[5]

        # Fractional coordinates should be rejected rather than truncated
        for encoding in (dense_arr, sparse_arr, rle_arr, sparse_arr.transpose((1, 2, 0))):
            with g.pytest.raises(TypeError):
                encoding.get_value((-0.5, 0, 0))

        # Mixed integer types (e.g. uint64 + int) should not coerce to float
        mixed_idx = (np.uint64(1), 2, 0)
        for encoding, expected in (
            (dense_arr, arr),
            (sparse_arr, arr),
            (rle_arr, arr),
            (brle_arr, arr % 2 == 1),
            (enc.TransposedEncoding(dense_arr, (0, 1, 2)), arr),
        ):
            assert encoding.get_value(mixed_idx) == expected[1, 2, 0]

        # Sparse scalar get_value on a large grid should use scalar CSC lookup
        large_sparse = enc.SparseEncoding(
            np.array([[100, 100, 100]], dtype=np.intp),
            np.array([True], dtype=bool),
            shape=(200, 200, 200),
        )
        assert bool(large_sparse.get_value((100, 100, 100))) is True
        assert bool(large_sparse.get_value((0, 0, 0))) is False

        # Inferred uint64 shape should flip cleanly without float promotion
        inferred_u64 = enc.SparseEncoding(
            sparse_arr.sparse_indices.astype(np.uint64),
            sparse_arr.sparse_values,
        )
        flipped_u64 = inferred_u64.flip(0)
        np.testing.assert_equal(flipped_u64.dense, np.flip(arr, 0))
        assert flipped_u64.get_value((0, 2, 3)) == np.flip(arr, 0)[0, 2, 3]
        np.testing.assert_equal(
            np.flip(arr, 0)[tuple(flipped_u64.sparse_indices.T)],
            flipped_u64.sparse_values,
        )

        # Non-involution transpose (1, 2, 0) where perm != inv_perm
        perm = (1, 2, 0)
        t_expected = arr.transpose(perm)
        for t in (
            dense_arr.transpose(perm),
            enc.TransposedEncoding(dense_arr, perm),
            sparse_arr.transpose(perm),
            rle_arr.transpose(perm),
        ):
            assert t.shape == t_expected.shape
            np.testing.assert_equal(t.dense, t_expected)
            for idx in ((0, 0, 0), (2, 3, 1), (1, 0, 1)):
                assert t.get_value(idx) == t_expected[idx]
            pts = np.array([[2, 3, 1], [0, 1, 0], [1, 2, 1]])
            np.testing.assert_equal(t.gather_nd(pts), t_expected[tuple(pts.T)])
            if isinstance(t, enc.TransposedEncoding):
                np.testing.assert_equal(t.gather(pts), t_expected[tuple(pts.T)])
            # sparse_indices and sparse_values must match t_expected
            si = t.sparse_indices
            np.testing.assert_equal(t_expected[tuple(si.T)], t.sparse_values)

        # Flipped encoding: get_value, gather_nd, sparse_indices, and uint8 indices
        f_expected = np.flip(np.flip(arr, 0), 2)
        sparse_u8 = enc.SparseEncoding(
            sparse_arr.sparse_indices.astype(np.uint8),
            sparse_arr.sparse_values,
            shape=arr.shape,
        )
        for encoding in (dense_arr, sparse_arr, sparse_u8, rle_arr):
            f = encoding.flip((0, 2))
            np.testing.assert_equal(f.dense, f_expected)
            for idx in ((0, 0, 0), (1, 2, 3), (0, 1, 2)):
                assert f.get_value(idx) == f_expected[idx]
            pts = np.array([[0, 0, 0], [1, 2, 3], [0, 1, 2]], dtype=np.uint8)
            np.testing.assert_equal(f.gather_nd(pts), f_expected[tuple(pts.T)])
            si = f.sparse_indices
            np.testing.assert_equal(f_expected[tuple(si.T)], f.sparse_values)


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    g.unittest.main()
