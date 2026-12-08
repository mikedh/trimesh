"""
scene/queries.py
-----------------

`trimkit` queries against every node of a `Scene` where it currently
is: `trimkit.RayScene` and `trimkit.CollisionScene` with the scene's
instances passed in, and otherwise exactly trimkit's API. `MeshRay`
answers the `Trimesh.ray` queries of one mesh from the same `SceneRay`.
"""

import numpy as np
from trimkit import CollisionScene, RayScene

from .. import caching, util
from ..ray.parent import RayParent
from ..typed import ArrayLike, Integer, NDArray


def trimkit_meshes(geometry: dict) -> list:
    """
    Every geometry as the `(vertices, faces)` trimkit builds, in order,
    with anything that isn't a `Trimesh` as an empty mesh that nothing
    ever touches or hits so instance indexes line up with `geometry`.

    Parameters
    ------------
    geometry
      Keyed `{name: geometry}`, i.e. `Scene.geometry`.

    Returns
    ---------
    meshes : list of ((n, 3) float, (m, 3) int)
      One mesh per geometry.
    """
    empty = (np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64))
    meshes = dict.fromkeys(geometry, empty)
    meshes.update(
        {
            name: (value.vertices.view(np.ndarray), value.faces.view(np.ndarray))
            for name, value in geometry.items()
            if util.is_instance_named(value, "Trimesh")
        }
    )
    return list(meshes.values())


class SceneInstances:
    """
    Every node of a `Scene` as the instances trimkit queries take.
    To query other instances, such as many poses of a robot, call
    the trimkit base method with your own `instance_matrices`.
    """

    @property
    def instances(self) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """
        Where every node in `nodes` currently places its geometry.

        Returns
        ---------
        instance_matrices : (k, 4, 4) float
          Each node's transform from the base frame.
        instance_index : (k,) int
          The geometry each node places.
        """
        return self.scene.graph.instance_matrices(self.geometry)

    @property
    def nodes(self) -> NDArray:
        """
        The node of every instance, as `nodes[instances]` names them.

        Returns
        ---------
        nodes : (k,) object
          The scene graph's `nodes_geometry`.
        """
        nodes = np.zeros(len(self.scene.graph.nodes_geometry), dtype=object)
        nodes[:] = self.scene.graph.nodes_geometry
        return nodes

    def boxes(self):
        """
        `boxes` of every node where it currently is.

        Returns
        ---------
        boxes : trimkit.Boxes
          The world axis aligned box of each instance.
        """
        return super().boxes(*self.instances)

    def __reduce__(self):
        # rebuilt from the scene rather than from trimkit's own state
        return (type(self), (self.scene,))


class SceneRay(SceneInstances, RayScene):
    """
    A `trimkit.RayScene` of a `Scene`'s geometry that casts rays at
    every node of the scene where it currently is.
    """

    def __init__(self, scene):
        """
        Build every geometry once: moving nodes never rebuilds it.

        Parameters
        ----------
        scene : trimesh.Scene
          Scene to cast rays at.
        """
        super().__init__(trimkit_meshes(scene.geometry))
        self.scene = scene
        # the order of the meshes built, which instance indexes refer to
        self.geometry = tuple(scene.geometry)

    def intersect(self, origins, directions, **kwargs):
        """
        `trimkit.RayScene.intersect` of every node.

        Parameters
        ----------
        origins : (n, 3) float
          Where each ray starts.
        directions : (n, 3) float
          Each ray's direction, of any length.
        **kwargs
          Passed to `trimkit.RayScene.intersect`, i.e. `maximum_hits`.

        Returns
        ---------
        rays, instances, faces, distances
          As `trimkit.RayScene.intersect`, with `nodes[instances]`
          naming the node of each hit.
        """
        return super().intersect(origins, directions, *self.instances, **kwargs)

    def intersect_any(self, origins, directions):
        """
        `trimkit.RayScene.intersect_any` of every node.

        Parameters
        ----------
        origins : (n, 3) float
          Where each ray starts.
        directions : (n, 3) float
          Each ray's direction, of any length.

        Returns
        ---------
        hit : (n,) bool
          Whether each ray hits any node.
        """
        return super().intersect_any(origins, directions, *self.instances)


class SceneCollision(SceneInstances, CollisionScene):
    """
    A `trimkit.CollisionScene` of a `Scene`'s geometry that queries
    every node of the scene where it currently is.
    """

    def __init__(self, scene):
        """
        Build every geometry once: moving nodes never rebuilds it.

        Parameters
        ----------
        scene : trimesh.Scene
          Scene to query, a convex mesh measured as a solid.
        """
        super().__init__(
            trimkit_meshes(scene.geometry),
            convex=np.array(
                [
                    util.is_instance_named(value, "Trimesh") and value.is_convex
                    for value in scene.geometry.values()
                ],
                dtype=bool,
            ),
        )
        self.scene = scene
        # the order of the meshes built, which instance indexes refer to
        self.geometry = tuple(scene.geometry)

    def collides(self, **kwargs):
        """
        `trimkit.CollisionScene.collides` of every node.

        Parameters
        ----------
        **kwargs
          Passed to `trimkit.CollisionScene.collides`, i.e. `pairs`.

        Returns
        ---------
        result : trimkit.CollisionResult
          Rows of instance pairs, which `nodes` names.
        """
        return super().collides(*self.instances, **kwargs)

    def distances(self, **kwargs):
        """
        `trimkit.CollisionScene.distances` of every node.

        Parameters
        ----------
        **kwargs
          Passed to `trimkit.CollisionScene.distances`, i.e. `pairs`.

        Returns
        ---------
        result : trimkit.CollisionResult
          Rows of instance pairs, which `nodes` names.
        """
        return super().distances(*self.instances, **kwargs)


class MeshRay(RayParent):
    """
    The `Trimesh.ray` queries of one mesh, answered by
    the `SceneRay` of a scene that holds only that mesh.
    """

    def __init__(self, mesh):
        """
        Nothing is built until the first query.

        Parameters
        ----------
        mesh : trimesh.Trimesh
          Mesh to cast rays at.
        """
        self.mesh = mesh
        self._cache = caching.Cache(id_function=self.mesh.__hash__)

    @caching.cache_decorator
    def scene(self):
        """
        The mesh alone in a scene.

        Returns
        ---------
        scene : trimesh.Scene
          Whose `ray` is rebuilt only when the mesh changes.
        """
        return self.mesh.scene()

    def intersects_id(
        self,
        ray_origins: ArrayLike,
        ray_directions: ArrayLike,
        multiple_hits: bool = True,
        max_hits: Integer | None = None,
        return_locations: bool = False,
    ):
        """
        Find the triangles hit by each ray, nearest first.

        Parameters
        ----------
        ray_origins : (n, 3) float
          Origins of rays
        ray_directions : (n, 3) float
          Direction (vector) of rays
        multiple_hits : bool
          Every hit along each ray, or only its first
        max_hits : None or int
          The most hits per ray, or every hit
        return_locations : bool
          Also return where each hit is

        Returns
        ---------
        index_tri : (m,) int
          Indexes of mesh.faces
        index_ray : (m,) int
          Indexes of ray
        locations : (m, 3) float
          Intersection points, only returned if `return_locations`
        """
        origins = np.asarray(ray_origins, dtype=np.float64)
        directions = np.asarray(ray_directions, dtype=np.float64)
        if not multiple_hits:
            max_hits = 1
        rays, _, faces, distances = self.scene.ray.intersect(
            origins, directions, maximum_hits=max_hits
        )
        if not return_locations:
            return faces, rays
        # trimkit's distances are along the ray in world units
        along = util.unitize(directions)[rays] * distances.reshape((-1, 1))
        return faces, rays, origins[rays] + along

    def intersects_any(self, ray_origins: ArrayLike, ray_directions: ArrayLike):
        """
        Check if each ray hits the surface.

        Parameters
        -----------
        ray_origins : (n, 3) float
          Origins of rays
        ray_directions : (n, 3) float
          Direction (vector) of rays

        Returns
        ----------
        hit : (n,) bool
          Did each ray hit the surface
        """
        return self.scene.ray.intersect_any(
            np.asarray(ray_origins, dtype=np.float64),
            np.asarray(ray_directions, dtype=np.float64),
        )
