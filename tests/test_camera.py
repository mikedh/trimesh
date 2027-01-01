try:
    from . import generic as g
except BaseException:
    import generic as g

import numpy as np
import pytest


@pytest.mark.parametrize("intrinsic", ["focal", "fov"])
@pytest.mark.parametrize("cached", [False, True])
def test_copy_intrinsics(intrinsic, cached):
    camera = g.trimesh.scene.Camera(
        name="camera", resolution=(320, 240), **{intrinsic: (60, 40)}
    )
    if cached:
        # Copying should work whether derived intrinsics have been read or not.
        _ = camera.focal, camera.fov
    copied = camera.copy()
    assert copied.name == camera.name
    assert copied is not camera
    np.testing.assert_allclose(copied.K, camera.K)

    copied.resolution = (640, 480)
    np.testing.assert_array_equal(camera.resolution, (320, 240))
    camera.resolution = copied.resolution
    # A copy must retain which intrinsic stays fixed when resolution changes.
    np.testing.assert_allclose(copied.focal, camera.focal)
    np.testing.assert_allclose(copied.fov, camera.fov)


@pytest.mark.parametrize("scene", [False, True])
def test_copy_clipping(scene):
    camera = g.trimesh.scene.Camera(fov=(60, 40), z_near=0.5, z_far=5000)
    copied = g.trimesh.Scene(camera=camera).copy().camera if scene else camera.copy()
    assert copied.z_near == camera.z_near
    assert copied.z_far == camera.z_far
    copied.z_near = 1.0
    assert camera.z_near == 0.5


@pytest.mark.parametrize("resolution", [None, (640, 480), (1280, 660), (480, 640)])
def test_default_rays_match_viewer(resolution):
    scene = g.trimesh.Scene(g.trimesh.creation.box())
    scene.set_camera(angles=(0.3, 0.2, 0.1))
    if resolution is not None:
        # the viewer sets resolution after the camera has been created
        scene.camera.resolution = resolution

    for current in (scene, scene.copy()):
        origins, vectors, pixels = current.camera_rays()
        # project a point on every ray into window coordinates using the
        # `gluPerspective(fov[1], width / height)` that `SceneViewer` draws with
        points = g.trimesh.transform_points(
            origins + vectors, np.linalg.inv(current.camera_transform)
        )
        width, height = current.camera.resolution
        focal = (height / 2.0) / np.tan(np.radians(current.camera.fov[1] / 2.0))
        window = focal * points[:, :2] / -points[:, 2:] + [width / 2.0, height / 2.0]
        # every ray has to go through the center of its own pixel
        np.testing.assert_allclose(window, pixels + 0.5, atol=1e-6)


@pytest.mark.parametrize("fov", [None, (60, 45)])
@pytest.mark.parametrize("resolution", [None, (480, 640), (1280, 660)])
@pytest.mark.parametrize("extents", [(4, 1, 1), (1, 4, 1), (1, 1, 4)])
def test_set_camera_fits_bounds(extents, resolution, fov):
    scene = g.trimesh.Scene(g.trimesh.creation.box(extents=extents))
    # the second call reuses the camera created by the first
    for angles in [None, (0.3, 0.2, 0.1)]:
        camera = scene.set_camera(angles=angles, resolution=resolution, fov=fov)
        points = g.trimesh.transform_points(
            scene.bounds, np.linalg.inv(scene.camera_transform)
        )
        # position in the image where 1.0 is exactly on the edge
        view = points[:, :2] / -points[:, 2:] / np.tan(np.radians(camera.fov) / 2)
        # the bounds have to touch the edge of the image without being cut off
        assert np.isclose(np.abs(view).max(), 1.0)


def test_explicit_intrinsics_kept():
    # intrinsics which were passed have to survive a resolution change
    camera = g.trimesh.Scene(g.trimesh.creation.box()).camera
    camera.fov = (60, 45)
    camera.resolution = (1280, 660)
    np.testing.assert_array_equal(camera.fov, (60, 45))

    camera.K = [[600, 0, 320], [0, 700, 240], [0, 0, 1]]
    camera.resolution = (1280, 660)
    np.testing.assert_allclose(camera.K, [[600, 0, 640], [0, 700, 330], [0, 0, 1]])


class CameraTests(g.unittest.TestCase):
    def test_angles(self):
        for resolution in [(1, 1), (4, 3), (7, 5)]:
            camera = g.trimesh.scene.Camera(resolution=resolution, fov=(60, 45))
            angles = camera.angles()
            rays, pixels = camera.to_rays()

            assert angles.shape == (np.prod(resolution), 2)
            expected = np.arctan((camera.resolution / 2.0 - pixels - 0.5) / camera.focal)
            np.testing.assert_allclose(angles, expected, atol=1e-15)
            np.testing.assert_allclose(
                np.tan(angles), rays[:, :2] / rays[:, 2:3], atol=1e-15
            )

    def test_K(self):
        resolution = (320, 240)
        fov = (60, 40)
        camera = g.trimesh.scene.Camera(resolution=resolution, fov=fov)

        # ground truth matrix
        K_expected = np.array(
            [[277.128, 0, 160], [0, 329.697, 120], [0, 0, 1]], dtype=np.float64
        )

        assert np.allclose(camera.K, K_expected, rtol=1e-3)

        # check to make sure assignment from matrix works
        K_set = K_expected.copy()
        K_set[:2, 2] = 300
        camera.K = K_set
        assert np.allclose(camera.resolution, 600)

    def test_consistency(self):
        resolution = (320, 240)
        focal = None
        fov = (60, 40)
        camera = g.trimesh.scene.Camera(resolution=resolution, focal=focal, fov=fov)
        assert np.allclose(camera.fov, fov)
        camera = g.trimesh.scene.Camera(
            resolution=resolution, focal=camera.focal, fov=None
        )
        assert np.allclose(camera.fov, fov)

    def test_focal_updates_on_resolution_change(self):
        """
        Test changing resolution with set fov updates focal.
        """
        base_res = (320, 240)
        updated_res = (640, 480)
        fov = (60, 40)

        # start with initial data
        base_cam = g.trimesh.scene.Camera(resolution=base_res, fov=fov)
        # update both focal length and resolution
        base_focal = base_cam.focal
        base_cam.resolution = updated_res

        assert not g.np.allclose(base_cam.focal, base_focal)

        # camera created with same arguments should
        # have the same values
        new_cam = g.trimesh.scene.Camera(resolution=updated_res, fov=fov)
        assert g.np.allclose(base_cam.focal, new_cam.focal)

    def test_fov_updates_on_resolution_change(self):
        """
        Test changing resolution with set focal updates fov.
        """
        base_res = (320, 240)
        updated_res = (640, 480)
        focal = (100, 100)
        base_cam = g.trimesh.scene.Camera(resolution=base_res, focal=focal)
        base_fov = base_cam.fov
        base_cam.resolution = updated_res
        assert base_cam.fov is not base_fov
        new_cam = g.trimesh.scene.Camera(
            resolution=updated_res,
            focal=focal,
        )
        np.testing.assert_allclose(base_cam.fov, new_cam.fov)

    def test_lookat(self):
        """
        Test the "look at points" function
        """
        # original points
        ori = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])

        # draw inside the block: `g.random` gave every iteration the same
        # extents and offset so this tested one camera ten times
        with g.RandomSeed() as r:
            for _i in range(10):
                # set the extents to be random but positive
                extents = r.random() * 10
                points = g.trimesh.util.stack_3D(ori.copy() * extents)

                fov = g.np.array([20, 50])

                # offset the points by a random amount
                offset = (r.random(3) - 0.5) * 100
                moved = points + offset
                T = g.trimesh.scene.cameras.look_at(moved, fov)

                # check using trig
                check = (np.ptp(points, axis=0)[:2] / 2.0) / g.np.tan(np.radians(fov / 2))

                # `look_at` returns a camera-to-world pose so the distance is
                # from the camera back to what it's pointed at: comparing the
                # world-to-camera translation against this only ever passed
                # because the offset was a fixed large negative number
                distance = T[2, 3] - moved[:, 2].mean()

                # camera should be far enough back to fit every point in frame
                assert distance + 1e-8 >= check.max()

        # just run to test other arguments
        # TODO(unknown): find the way to test it correctly
        g.trimesh.scene.cameras.look_at(points, fov, center=points[0])
        g.trimesh.scene.cameras.look_at(points, fov, distance=1)

    def test_ray_index(self):
        # make sure to_rays is giving valid indexes
        s = g.trimesh.scene.Scene()
        res = g.np.array([512, 512])
        for i in range(0, 1000, 79):
            current = res + i
            s.camera.resolution = current
            # get ray index of camera
            rid = s.camera.to_rays()[1]
            assert all(rid.min(axis=0) == 0)
            assert all(rid.max(axis=0) == current - 1)

    def test_scaled_copy(self):
        s = g.get_mesh("cycloidal.3DXML")

        s.units = "mm"
        assert s.camera_transform.shape == (4, 4)

        # the camera node should have been removed on copy
        b = s.convert_units("m")
        assert b.camera_transform.shape == (4, 4)


if __name__ == "__main__":
    g.trimesh.util.attach_to_log()
    g.unittest.main()
