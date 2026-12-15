"""
A basic slow implementation of ray- triangle queries.
"""

import itertools

import numpy as np

from .. import util
from ..constants import tol
from ..typed import ArrayLike, Integer, NDArray, Sequence
from .parent import RayMesh


class RayScene:
    """
    Meshes cast against with numpy, answering the queries of
    `trimkit.RayScene` where that isn't installed: every query
    names its instances, which mesh is placed where, and by
    default places each mesh once where it is.
    """

    def __init__(self, meshes: Sequence):
        """
        Build a bounding volume hierarchy of every mesh once.

        Parameters
        ----------
        meshes : sequence of ((n, 3) float, (m, 3) int)
          The `(vertices, faces)` of each mesh.
        """
        self.meshes = [
            (np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int64))
            for v, f in meshes
        ]
        self.triangles = [v[f].reshape((-1, 3, 3)) for v, f in self.meshes]
        self.hierarchies = [bounding_volume_hierarchy(t) for t in self.triangles]

    def __reduce__(self) -> tuple:
        # rebuilt from the meshes it was constructed with
        return (type(self), (self.meshes,))

    def __len__(self) -> int:
        return len(self.meshes)

    def boxes(
        self,
        instance_matrices: ArrayLike | None = None,
        instance_index: ArrayLike | None = None,
    ):
        """
        The world axis aligned box of each instance.

        Parameters
        ----------
        instance_matrices : None or (k, 4, 4) float
          Each instance's transform, or the identity.
        instance_index : None or (k,) int
          Which mesh each instance places, or each mesh once.

        Returns
        ---------
        boxes : trimkit.Boxes or rtree.index.Index
          One box per instance from `util.bounds_tree`, a mesh
          without faces being a point at its translation.
        """
        matrices, index = default_instances(
            len(self.meshes), instance_matrices, instance_index
        )
        bounds = np.array(
            [
                (t.min(axis=(0, 1), initial=np.inf), t.max(axis=(0, 1), initial=-np.inf))
                for t in self.triangles
            ]
        ).reshape((-1, 2, 3))
        bounds[~np.isfinite(bounds)] = 0.0
        # every corner of each instance's box moved where it is
        select = np.array(list(itertools.product([0, 1], repeat=3)), dtype=bool)
        corners = np.where(select, bounds[index, 1, None], bounds[index, 0, None])
        moved = (
            corners @ matrices[:, :3, :3].transpose(0, 2, 1) + matrices[:, None, :3, 3]
        )
        return util.bounds_tree(np.stack((moved.min(axis=1), moved.max(axis=1)), axis=1))

    def intersect(
        self,
        origins: ArrayLike,
        directions: ArrayLike,
        instance_matrices: ArrayLike | None = None,
        instance_index: ArrayLike | None = None,
        *,
        maximum_hits: Integer | None = None,
    ) -> tuple[
        NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]
    ]:
        """
        Where each ray crosses the surface, nearest first, from either side.

        Parameters
        ----------
        origins : (r, 3) or (3,) float
          Where each ray starts, or where every ray starts.
        directions : (r, 3) or (3,) float
          Each ray's direction, of any length.
        instance_matrices : None or (k, 4, 4) float
          Each instance's transform, or the identity.
        instance_index : None or (k,) int
          Which mesh each instance places, or each mesh once.
        maximum_hits : None or int
          The most hits to report per ray, or every hit.

        Returns
        ---------
        rays : (h,) int
          Ray of each hit, sorted by ray and then distance, where
          a crossing at a shared edge or vertex is one hit.
        instances : (h,) int
          Instance of each hit.
        faces : (h,) int
          Face of each hit in its instance's mesh.
        distances : (h,) float
          Distance from the ray's origin to each hit.
        """
        origins, directions = np.broadcast_arrays(
            np.asarray(origins, dtype=np.float64).reshape((-1, 3)),
            np.asarray(directions, dtype=np.float64).reshape((-1, 3)),
        )
        unit = util.unitize(directions)
        matrices, index = default_instances(
            len(self.meshes), instance_matrices, instance_index
        )
        # moved into an instance's frame by the inverse of its transform
        # the parameter along the moved unit direction is world distance
        hits = [
            hierarchy_hits(
                self.triangles[mesh],
                self.hierarchies[mesh],
                origins @ inverse[:3, :3].T + inverse[:3, 3],
                unit @ inverse[:3, :3].T,
            )
            for inverse, mesh in zip(np.linalg.inv(matrices), index)
        ]
        instances = np.repeat(np.arange(len(hits)), [len(hit[0]) for hit in hits])
        empty = (np.zeros(0, dtype=np.int64),) * 2 + (np.zeros(0),)
        faces, rays, distances = (np.concatenate(c) for c in zip(*hits, empty))

        order = np.lexsort((distances, rays))
        rays, distances = rays[order], distances[order]
        # a crossing found on every face around a shared edge or vertex is one hit
        keep = np.ones(len(rays), dtype=bool)
        keep[1:] = (rays[1:] != rays[:-1]) | (np.diff(distances) > tol.merge)
        if maximum_hits is not None:
            # the rank of each kept hit along its ray
            kept = rays[keep]
            keep[keep] = np.arange(len(kept)) - np.searchsorted(kept, kept) < maximum_hits
        order = order[keep]
        return rays[keep], instances[order], faces[order], distances[keep]

    def intersect_any(
        self,
        origins: ArrayLike,
        directions: ArrayLike,
        instance_matrices: ArrayLike | None = None,
        instance_index: ArrayLike | None = None,
    ) -> NDArray[np.bool_]:
        """
        Whether each ray hits anything.

        Parameters
        ----------
        origins : (r, 3) or (3,) float
          Where each ray starts, or where every ray starts.
        directions : (r, 3) or (3,) float
          Each ray's direction, of any length.
        instance_matrices : None or (k, 4, 4) float
          Each instance's transform, or the identity.
        instance_index : None or (k,) int
          Which mesh each instance places, or each mesh once.

        Returns
        ---------
        hits : (r,) bool
          True for every ray that hits a triangle.
        """
        count = max(np.size(origins), np.size(directions)) // 3
        # this class's own query as a subclass may take no instances
        rays = RayScene.intersect(
            self, origins, directions, instance_matrices, instance_index, maximum_hits=1
        )[0]
        return np.bincount(rays, minlength=count) > 0


# the ray queries of one mesh: numpy's `RayScene` where trimkit isn't installed
RayMeshIntersector = RayMesh


def default_instances(
    count: Integer, instance_matrices: ArrayLike | None, instance_index: ArrayLike | None
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """
    The instances a `RayScene` query names, or each mesh once where it is.

    Parameters
    ----------
    count
      How many meshes the scene holds.
    instance_matrices : None or (k, 4, 4) float
      Each instance's transform from its mesh into the scene.
    instance_index : None or (k,) int
      Which mesh each instance places.

    Returns
    ---------
    instance_matrices : (k, 4, 4) float
      Each instance's transform.
    instance_index : (k,) int
      Which mesh each instance places.
    """
    if instance_index is None:
        instance_index = np.arange(count)
    instance_index = np.asarray(instance_index, dtype=np.int64).reshape(-1)
    if instance_matrices is None:
        instance_matrices = np.tile(np.eye(4), (len(instance_index), 1, 1))
    return np.asarray(instance_matrices, dtype=np.float64), instance_index


def ray_triangle_id(
    triangles,
    ray_origins,
    ray_directions,
    triangles_normal=None,
    tree=None,
    multiple_hits=True,
):
    """
    Find the intersections between a group of triangles and rays

    Parameters
    -------------
    triangles : (n, 3, 3) float
      Triangles in space
    ray_origins : (m, 3) float
      Ray origin points
    ray_directions : (m, 3) float
      Ray direction vectors
    triangles_normal : None
      Unused, as hits come from the vertices alone
    tree : None
      Unused, as a bounding volume hierarchy finds the candidates
    multiple_hits : bool
      Consider multiple hits of each ray or not

    Returns
    -----------
    index_triangle : (h,) int
      Index of triangles hit, sorted by ray then distance
    index_ray : (h,) int
      Index of ray that hit triangle
    locations : (h, 3) float
      Position of intersection in space
    """
    triangles = np.asanyarray(triangles, dtype=np.float64).reshape((-1, 3, 3))
    origins = np.asanyarray(ray_origins, dtype=np.float64).reshape((-1, 3))
    directions = np.asanyarray(ray_directions, dtype=np.float64).reshape((-1, 3))
    index_tri, index_ray, distance = hierarchy_hits(
        triangles, bounding_volume_hierarchy(triangles), origins, directions
    )
    # sorted by ray then distance, keeping only the nearest if asked
    sorting = np.lexsort((distance, index_ray))
    if not multiple_hits:
        sorting = sorting[np.unique(index_ray[sorting], return_index=True)[1]]
    index_tri, index_ray = index_tri[sorting], index_ray[sorting]
    locations = origins[index_ray] + directions[index_ray] * distance[sorting, None]
    return index_tri, index_ray, locations


def hierarchy_hits(
    triangles: NDArray[np.float64],
    hierarchy: tuple,
    origins: NDArray[np.float64],
    directions: NDArray[np.float64],
    batch_size: Integer = 2**12,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """
    Every hit of every ray on the triangles, in no order.

    Parameters
    -------------
    triangles : (n, 3, 3) float
      Triangles in space
    hierarchy
      From `bounding_volume_hierarchy(triangles)`
    origins : (m, 3) float
      Ray origin points
    directions : (m, 3) float
      Ray direction vectors
    batch_size
      The most rays traced at once, which bounds memory

    Returns
    -----------
    index_triangle : (h,) int
      Index of triangles hit
    index_ray : (h,) int
      Index of ray that hit triangle
    distance : (h,) float
      Of each hit along its ray, in lengths of its direction
    """
    order, levels = hierarchy
    # coordinates first so every gather by ray is contiguous
    rays = np.stack((origins.T, directions.T))
    every = np.arange(len(origins), dtype=np.int64)
    found = [(np.zeros(0, dtype=np.int64),) * 2 + (np.zeros(0),)]
    with np.errstate(divide="ignore", invalid="ignore"):
        for ray in np.split(every, every[batch_size::batch_size]):
            # every ray of the batch down one depth at a time, from below
            # the root as a ray that misses it misses both its children
            node = np.zeros(len(ray), dtype=np.int64)
            for level in levels:
                ray, node = np.repeat(ray, 2), (node[:, None] * 2 + [0, 1]).ravel()
                # NaN, from a padded node or a ray exactly on a padded face
                # it is parallel to, never enters: no triangle is that close
                origin, direction = np.take(rays, ray, axis=2)
                slabs = (np.take(level, node, axis=2) - origin) / direction
                near = np.maximum(np.minimum(*slabs).max(axis=0), 0.0)
                keep = near <= np.maximum(*slabs).min(axis=0)
                ray, node = ray[keep], node[keep]

            # Moller-Trumbore: distance and barycentric (u, v) in one pass
            triangle = order[node]
            vertices = np.take(triangles, triangle, axis=0).transpose(1, 2, 0)
            edge_one, edge_two = vertices[1:] - vertices[0]
            origin, direction = np.take(rays, ray, axis=2)
            offset = origin - vertices[0]
            cross_direction = np.cross(direction, edge_two, axis=0)
            cross_offset = np.cross(offset, edge_one, axis=0)
            determinant = (edge_one * cross_direction).sum(axis=0)
            u = (offset * cross_direction).sum(axis=0) / determinant
            v = (direction * cross_offset).sum(axis=0) / determinant
            distance = (edge_two * cross_offset).sum(axis=0) / determinant
            # a degenerate or parallel triangle divides by zero and fails
            hit = (u > -tol.zero) & (v > -tol.zero) & (u + v < 1.0 + tol.zero)
            # forward of the origin by the same projection as before
            hit &= distance * (direction * direction).sum(axis=0) > -1e-6
            found.append((triangle[hit], ray[hit], distance[hit]))
    return tuple(np.concatenate(column) for column in zip(*found))


def bounding_volume_hierarchy(
    triangles: ArrayLike,
) -> tuple[NDArray[np.int64], list[NDArray[np.float64]]]:
    """
    A complete binary tree of axis aligned boxes with one triangle
    in each leaf, sorted along a Morton curve of their centroids.
    Node `j` at one depth has the children `2j` and `2j + 1`.

    Parameters
    ------------
    triangles : (n, 3, 3) float
      Triangles in space.

    Returns
    ----------
    order : (n,) int
      The triangle in each leaf.
    levels : (depth,) list of (2, 3, 2**k) float
      The lower and upper corner of every node's box at each
      depth below the root, padded by `tol.merge`, and NaN where
      a node holds no triangle so that no ray ever enters it.
    """
    triangles = np.asanyarray(triangles, dtype=np.float64).reshape((-1, 3, 3))
    count = len(triangles)
    # (vertex, axis, triangle) so each reduction is between rows
    vertices = triangles.transpose(1, 2, 0)
    lower = np.minimum(np.minimum(vertices[0], vertices[1]), vertices[2])
    upper = np.maximum(np.maximum(vertices[0], vertices[1]), vertices[2])

    # 16 bits per axis interleaved into a 48 bit Morton code
    centroids = vertices[0] + vertices[1] + vertices[2]
    start = centroids.min(axis=1, initial=np.inf)
    span = max((centroids.max(axis=1, initial=-np.inf) - start).max(), tol.merge)
    scale = np.iinfo(np.uint16).max / span
    quantized = ((centroids.T - start) * scale).astype(">u2", order="C")
    bits = np.unpackbits(quantized.view(np.uint8).reshape((-1, 3, 2)), axis=2)
    code = np.packbits(bits.swapaxes(1, 2).reshape((-1, 48)), axis=1)
    order = np.lexsort(code.T[::-1]).astype(np.int64)

    # every leaf's box as (lower, -upper) so `fmin` merges siblings,
    # with NaN out to a power of two and no root as no ray tests it
    pad = tol.merge * np.abs(triangles).max(initial=0.0, where=np.isfinite(triangles))
    depth = max(count - 1, 1).bit_length()
    leaves = np.full((2, 3, 2**depth), np.nan)
    leaves[0, :, :count] = lower[:, order] - pad
    leaves[1, :, :count] = -upper[:, order] - pad
    merged = itertools.accumulate(
        range(depth - 1),
        lambda child, _: np.fmin(child[:, :, ::2], child[:, :, 1::2]),
        initial=leaves,
    )
    levels = [level * [[[1.0]], [[-1.0]]] for level in merged][::-1]
    return order, levels
