"""
scene/queries.py
-----------------

`Scene.ray` and `Scene.collision`: a `RayScene` and `CollisionScene`
of a scene's geometry whose queries take every node of the scene
where it currently is, instance `i` being `graph.nodes_geometry[i]`,
and are otherwise exactly trimkit's. To query other instances, such
as many poses of a robot, call the base class method with your own.
"""

import numpy as np

from .. import util

if util.has_module("trimkit"):
    from trimkit import CollisionScene, RayScene
else:
    from ..ray.ray_triangle import RayScene

    # `Scene.collision` requires trimkit and raises before it is reached
    CollisionScene = object


def scene_meshes(scene) -> list:
    """
    Every geometry as `(vertices, faces)` in order, with anything
    that isn't a `Trimesh` as an empty mesh nothing ever hits so
    instance indexes line up with `scene.geometry`.

    Parameters
    ------------
    scene : trimesh.Scene
      Scene whose geometry is built.

    Returns
    ---------
    meshes : list of ((n, 3) float, (m, 3) int)
      One mesh per geometry.
    """
    empty = (np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64))
    meshes = dict.fromkeys(scene.geometry, empty)
    meshes.update(
        {
            name: (value.vertices.view(np.ndarray), value.faces.view(np.ndarray))
            for name, value in scene.geometry.items()
            if util.is_instance_named(value, "Trimesh")
        }
    )
    return list(meshes.values())


class SceneRay(RayScene):
    """
    A `trimkit.RayScene`, or numpy's where it isn't installed, of
    a `Scene`'s geometry casting at every node where it currently is.
    """

    def __init__(self, scene):
        """
        Build every geometry once: moving nodes never rebuilds it.

        Parameters
        ----------
        scene : trimesh.Scene
          Scene to cast rays at.
        """
        super().__init__(scene_meshes(scene))
        self.scene = scene
        # the order of the meshes built, which instance indexes refer to
        self.geometry = tuple(scene.geometry)

    def __reduce__(self) -> tuple:
        return (type(self), (self.scene,))

    def boxes(self):
        """
        `RayScene.boxes` of every node.

        Returns
        ---------
        boxes : trimkit.Boxes or rtree.index.Index
          The world box of each node in `graph.nodes_geometry`.
        """
        return super().boxes(*self.scene.graph.instance_matrices(self.geometry))

    def intersect(self, origins, directions, **kwargs):
        """
        `RayScene.intersect` of every node.

        Parameters
        ----------
        origins : (r, 3) float
          Where each ray starts.
        directions : (r, 3) float
          Each ray's direction, of any length.
        **kwargs
          Passed to `RayScene.intersect`, i.e. `maximum_hits`.

        Returns
        ---------
        rays, instances, faces, distances
          As `RayScene.intersect`, `instances` indexing `graph.nodes_geometry`.
        """
        return super().intersect(
            origins,
            directions,
            *self.scene.graph.instance_matrices(self.geometry),
            **kwargs,
        )

    def intersect_any(self, origins, directions):
        """
        `RayScene.intersect_any` of every node.

        Parameters
        ----------
        origins : (r, 3) float
          Where each ray starts.
        directions : (r, 3) float
          Each ray's direction, of any length.

        Returns
        ---------
        hits : (r,) bool
          Whether each ray hits any node.
        """
        return super().intersect_any(
            origins, directions, *self.scene.graph.instance_matrices(self.geometry)
        )


class SceneCollision(CollisionScene):
    """
    A `trimkit.CollisionScene` of a `Scene`'s geometry querying
    every node where it currently is, a convex mesh as a solid.
    """

    def __init__(self, scene):
        """
        Build every geometry once: moving nodes never rebuilds it.

        Parameters
        ----------
        scene : trimesh.Scene
          Scene to query.
        """
        convex = [
            util.is_instance_named(value, "Trimesh") and value.is_convex
            for value in scene.geometry.values()
        ]
        super().__init__(scene_meshes(scene), convex=np.array(convex, dtype=bool))
        self.scene = scene
        # the order of the meshes built, which instance indexes refer to
        self.geometry = tuple(scene.geometry)

    def __reduce__(self) -> tuple:
        return (type(self), (self.scene,))

    def boxes(self):
        """
        `CollisionScene.boxes` of every node.

        Returns
        ---------
        boxes : trimkit.Boxes
          The world box of each node in `graph.nodes_geometry`.
        """
        return super().boxes(*self.scene.graph.instance_matrices(self.geometry))

    def collides(self, **kwargs):
        """
        `CollisionScene.collides` of every node.

        Parameters
        ----------
        **kwargs
          Passed to `CollisionScene.collides`, i.e. `pairs`.

        Returns
        ---------
        result : trimkit.CollisionResult
          Rows of pairs indexing `graph.nodes_geometry`.
        """
        return super().collides(
            *self.scene.graph.instance_matrices(self.geometry), **kwargs
        )

    def distances(self, **kwargs):
        """
        `CollisionScene.distances` of every node.

        Parameters
        ----------
        **kwargs
          Passed to `CollisionScene.distances`, i.e. `pairs`.

        Returns
        ---------
        result : trimkit.CollisionResult
          Rows of pairs indexing `graph.nodes_geometry`.
        """
        return super().distances(
            *self.scene.graph.instance_matrices(self.geometry), **kwargs
        )
