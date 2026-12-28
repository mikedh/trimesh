try:
    from . import generic as g
except BaseException:
    import generic as g


def test_all_exists():
    # every name in `__all__` should be an attribute — a stale
    # entry breaks `from trimesh.viewer import *`
    from trimesh import viewer

    assert all(hasattr(viewer, name) for name in viewer.__all__)


class ViewerTest(g.unittest.TestCase):
    def test_viewer(self):
        # if the runner has not asked to include rendering exit
        if not g.include_rendering:
            return

        from pyglet import gl

        # set a GL config that fixes a depth buffer issue in xvfb
        # this should raise an exception if pyglet can't get a library
        window_conf = gl.Config(double_buffer=True, depth_size=24)

        # make a sphere
        mesh = g.trimesh.creation.icosphere()

        # get a scene object containing the mesh, this is equivalent to:
        # scene = trimesh.scene.Scene(mesh)
        scene = mesh.scene()

        # run the actual render call
        png = scene.save_image(resolution=[1920, 1080], window_conf=window_conf)

        assert len(png) > 0

    def test_camera_rays(self):
        if not g.include_rendering:
            return
        from PIL import Image
        from pyglet import gl

        # a wide mesh so there is something near the left and right edges
        mesh = g.trimesh.creation.box(extents=[4, 1, 1])
        scene = mesh.scene()
        window_conf = gl.Config(double_buffer=True, depth_size=24)
        png = scene.save_image(resolution=[320, 180], window_conf=window_conf)
        image = Image.open(g.trimesh.util.wrap_as_stream(png)).convert("L")
        # index as (x, y) from the bottom left on a white background
        drawn = g.np.asarray(image)[::-1].T != 255

        origins, vectors, pixels = scene.camera_rays()
        hit = g.np.zeros(drawn.shape, dtype=bool)
        hit[tuple(pixels.T)] = mesh.ray.intersects_any(origins, vectors)
        # rays should hit exactly the pixels where the mesh was drawn
        # other than rasterization differences along the silhouette
        assert drawn.any()
        assert (drawn != hit).mean() < 1e-3

    def test_methods(self):
        if not g.include_rendering:
            return
        # set a GL config that fixes a depth buffer issue in xvfb
        # this should raise an exception if pyglet can't get a library
        from pyglet import gl
        from pyglet.window import key

        from trimesh.viewer.windowed import SceneViewer

        window_conf = gl.Config(double_buffer=True, depth_size=24)

        # try the various toggles we have implemented
        key_check = [key.W, key.Z, key.C, key.A, key.G, key.M, key.F]

        scene = g.get_mesh("cycloidal.3DXML")
        scene.add_geometry(g.get_mesh("fuze.obj"))
        scene.add_geometry(g.get_mesh("2D/spline.DXF"))

        v = SceneViewer(scene=scene, start_loop=False, window_conf=window_conf)
        v.on_draw()

        # see if these do anything
        for k in key_check:
            v.on_key_press(symbol=k, modifiers=None)
            v.on_draw()

        # run the quit key toggle
        v.on_key_press(symbol=key.Q, modifiers=None)

    def test_reset_view(self):
        if not g.include_rendering:
            return
        from pyglet.window import key, mouse

        from trimesh.viewer.windowed import SceneViewer

        scene = g.trimesh.Scene(g.trimesh.creation.box(extents=[2, 1, 1]))
        initial = scene.camera_transform.copy()

        v = SceneViewer(scene=scene, start_loop=False)

        # a mouse drag should rotate the camera off the initial pose
        v.on_mouse_press(300, 300, mouse.LEFT, 0)
        v.on_mouse_drag(380, 340, 80, 40, mouse.LEFT, 0)
        assert not g.np.allclose(scene.camera_transform, initial)

        # `z` should snap the camera back without needing another event
        v.on_key_press(symbol=key.Z, modifiers=None)
        assert g.np.allclose(scene.camera_transform, initial)


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    g.unittest.main()
