"""
ray/parent.py
---------------

The ray queries of one mesh from a `RayScene` holding only it.
"""

import numpy as np

from .. import caching, util
from ..typed import ArrayLike, Integer
from .ray_util import contains_points


class RayMesh:
    """
    The ray queries of one mesh, answered by a `RayScene` that holds
    only that mesh: `trimkit.RayScene` where it is installed and
    otherwise `trimesh.ray.ray_triangle.RayScene`.
    """

    def __init__(self, mesh, engine=None):
        """
        Nothing is built until the first query.

        Parameters
        ----------
        mesh : trimesh.Trimesh
          Mesh to cast rays at.
        engine : None or type
          The `RayScene` class to build, or the fastest installed.
        """
        if engine is None and util.has_module("trimkit"):
            from trimkit import RayScene as engine
        elif engine is None:
            from .ray_triangle import RayScene as engine
        self.mesh = mesh
        self.engine = engine
        self._cache = caching.Cache(id_function=mesh.__hash__)

    def __reduce__(self) -> tuple:
        return (type(self), (self.mesh, self.engine))

    @caching.cache_decorator
    def scene(self):
        """
        The mesh built into `engine`, again only when it changes.

        Returns
        ---------
        scene : RayScene
          Of the mesh once where it is.
        """
        return self.engine(
            [(self.mesh.vertices.view(np.ndarray), self.mesh.faces.view(np.ndarray))]
        )

    def intersects_id(
        self,
        ray_origins: ArrayLike,
        ray_directions: ArrayLike,
        return_locations: bool = False,
        multiple_hits: bool = True,
        max_hits: Integer | None = None,
    ):
        """
        Find the triangles hit by each ray, nearest first.

        Parameters
        ----------
        ray_origins : (n, 3) float
          Origins of rays
        ray_directions : (n, 3) float
          Direction (vector) of rays
        return_locations : bool
          Also return where each hit is
        multiple_hits : bool
          Every hit along each ray, or only its first
        max_hits : None or int
          The most hits per ray, or every hit

        Returns
        ---------
        index_tri : (m,) int
          Indexes of mesh.faces
        index_ray : (m,) int
          Indexes of ray
        locations : (m, 3) float
          Intersection points, only returned if `return_locations`
        """
        origins = np.asarray(ray_origins, dtype=np.float64).reshape((-1, 3))
        directions = np.asarray(ray_directions, dtype=np.float64).reshape((-1, 3))
        if not multiple_hits:
            max_hits = 1
        rays, _, faces, distances = self.scene.intersect(
            origins, directions, maximum_hits=max_hits
        )
        if not return_locations:
            return faces, rays
        # distances are along each ray in world units
        along = util.unitize(directions)[rays] * distances.reshape((-1, 1))
        return faces, rays, origins[rays] + along

    def intersects_location(
        self, ray_origins: ArrayLike, ray_directions: ArrayLike, **kwargs
    ):
        """
        Return the cartesian locations where rays hit the mesh,
        where a hit on a shared edge or vertex is reported once.

        Parameters
        ------------
        ray_origins : (m, 3) float
          Ray origin points
        ray_directions : (m, 3) float
          Ray direction vectors
        kwargs
          Passed to `intersects_id`, i.e. `multiple_hits`

        Returns
        ---------
        locations : (n, 3) float
          Intersection points
        index_ray : (n,) int
          Array of ray indexes
        index_tri: (n,) int
          Array of triangle (face) indexes
        """
        index_tri, index_ray, locations = self.intersects_id(
            ray_origins, ray_directions, return_locations=True, **kwargs
        )
        return locations, index_ray, index_tri

    def intersects_first(self, ray_origins: ArrayLike, ray_directions: ArrayLike):
        """
        Find the index of the first triangle a ray hits.

        Parameters
        ----------
        ray_origins : (n, 3) float
          Origins of rays
        ray_directions : (n, 3) float
          Direction (vector) of rays

        Returns
        ----------
        triangle_index : (n,) int
          Index of triangle ray hit, or -1 if not hit
        """
        index_tri, index_ray = self.intersects_id(
            ray_origins, ray_directions, multiple_hits=False
        )
        result = np.full(len(np.reshape(ray_origins, (-1, 3))), -1, dtype=np.int64)
        result[index_ray] = index_tri
        return result

    def intersects_any(self, ray_origins: ArrayLike, ray_directions: ArrayLike):
        """
        Find out if each ray hit any triangle on the mesh.

        Parameters
        ------------
        ray_origins : (m, 3) float
          Ray origin points
        ray_directions : (m, 3) float
          Ray direction vectors

        Returns
        ---------
        hit : (m,) bool
          Whether any ray hit any triangle on the mesh
        """
        return self.scene.intersect_any(
            np.asarray(ray_origins, dtype=np.float64).reshape((-1, 3)),
            np.asarray(ray_directions, dtype=np.float64).reshape((-1, 3)),
        )

    def contains_points(self, points: ArrayLike):
        """
        Check if a mesh contains a list of points, using ray tests.

        If the point is on the surface of the mesh the behavior
        is undefined.

        Parameters
        ------------
        points : (n, 3) float
          Points in space

        Returns
        ---------
        contains : (n,) bool
          Whether point is inside mesh or not
        """
        return contains_points(self, points)
