"""
nsphere.py
--------------

Functions for fitting and minimizing nspheres:
circles, spheres, hyperspheres, etc.
"""

import numpy as np

from . import convex, util
from .constants import tol

try:
    # scipy is a soft dependency
    from scipy import spatial
    from scipy.optimize import leastsq
except BaseException as E:
    # raise the exception when someone tries to use it
    from . import exceptions

    leastsq = exceptions.ExceptionWrapper(E)
    spatial = exceptions.ExceptionWrapper(E)


def minimum_nsphere(obj):
    """
    Compute the minimum n- sphere for a mesh or a set of points.

    Uses the fact that the minimum n- sphere will be centered at one of
    the vertices of the furthest site voronoi diagram, which is n*log(n)
    but should be pretty fast due to using the scipy/qhull implementations
    of convex hulls and voronoi diagrams.

    Parameters
    ----------
    obj : (n, d) float or trimesh.Trimesh
      Points or mesh to find minimum bounding nsphere

    Returns
    ----------
    center : (d,) float
      Center of fitted n- sphere
    radius : float
      Radius of fitted n-sphere
    """

    # reduce the input points or mesh to the vertices of the convex hull
    # since we are computing the furthest site voronoi diagram this reduces
    # the input complexity substantially and returns the same value
    points = convex.hull_points(obj)

    # we are scaling the mesh to a unit cube
    # this used to pass qhull_options 'QbB' to Voronoi however this had a bug somewhere
    # to avoid this we scale to a unit cube ourselves inside this function
    points_origin = (points.min(axis=0) + points.max(axis=0)) / 2
    points_scale = np.ptp(points, axis=0).min()
    points = (points - points_origin) / points_scale

    # if all of the points are on an n-sphere which contains its center in their
    # hull it is already the minimum so skip the triangulation
    fit_C, fit_R, fit_E = fit_nsphere(points)
    if fit_E < 1e-6 and len(points) > points.shape[1] + 1:
        eq = spatial.ConvexHull(points).equations
        if (eq[:, :-1] @ fit_C + eq[:, -1] <= 1e-9).all():
            fit_R = (((points - fit_C) ** 2).sum(axis=1).max() ** 0.5) * points_scale
            return (fit_C * points_scale) + points_origin, fit_R

    # the minimum n-sphere is the circumsphere of a subset of the d + 1 points of
    # a furthest site delaunay simplex whose circumcenter is in the subset's hull
    # and any other such circumsphere is smaller, so pick the largest
    if len(points) <= points.shape[1] + 1:
        # not enough points to triangulate so use all of them
        simplices = np.arange(len(points))[None]
    else:
        try:
            simplices = spatial.Delaunay(points, furthest_site=True).simplices
        except spatial.QhullError:
            # cospherical points have to be joggled to be triangulated
            simplices = spatial.Delaunay(
                points, furthest_site=True, qhull_options="Qbb Qc Qz QJ"
            ).simplices
    tri = points[simplices]
    k = simplices.shape[1]
    # every subset of the points of each simplex as a boolean mask
    mask = ((np.arange(1, 2**k)[:, None] >> np.arange(k)) & 1).astype(bool)
    # weights of a circumcenter sum to one with equal distance to all of the subset
    gram = tri @ tri.transpose(0, 2, 1)
    pair = mask[:, :, None] & mask[:, None, :]
    system = np.zeros((len(tri), len(mask), k + 1, k + 1))
    system[..., :k, :k] = np.where(pair, 2 * gram[:, None], np.eye(k) * ~mask[:, :, None])
    system[..., :k, k] = system[..., k, :k] = mask
    target = np.ones((len(tri), len(mask), k + 1))
    target[..., :k] = np.where(mask, np.diagonal(gram, axis1=1, axis2=2)[:, None], 0)
    weight = (np.linalg.pinv(system) @ target[..., None])[..., :k, 0]
    center = (weight[:, :, None, :] @ tri[:, None])[:, :, 0]
    # distance from each circumcenter to its subset
    dist = np.where(
        mask, np.linalg.norm(center[:, :, None] - tri[:, None], axis=3), np.nan
    )
    # tolerances are relative: the gram system is ill conditioned for flat or
    # elongated input, so equal distances only hold to a few digits there
    far = np.nanmax(dist, 2)
    valid = (weight > -1e-7).all(axis=2) & (far - np.nanmin(dist, 2) < 1e-7 * far)
    i, j = np.unravel_index(np.argmax(np.where(valid, far, -1)), valid.shape)
    # the radius may never be smaller than the distance to the furthest point
    radius = max(far[i, j], np.linalg.norm(points - center[i, j], axis=1).max())
    return center[i, j] * points_scale + points_origin, radius * points_scale


def fit_nsphere(points, prior=None):
    """
    Fit an n-sphere to a set of points using least squares.

    Parameters
    ------------
    points : (n, d) float
      Points in space
    prior : (d,) float
      Best guess for center of nsphere

    Returns
    ---------
    center : (d,) float
      Location of center
    radius : float
      Mean radius across circle
    error : float
      Peak to peak value of deviation from mean radius
    """
    # make sure points are numpy array
    points = np.asanyarray(points, dtype=np.float64)
    # create ones so we can dot instead of using slower sum
    ones = np.ones(points.shape[1])

    def residuals(center):
        # do the axis sum with a dot
        # this gets called a LOT so worth optimizing
        radii_sq = np.dot((points - center) ** 2, ones)
        # residuals are difference between mean
        # use our sum mean vs .mean() as it is slightly faster
        return radii_sq - (radii_sq.sum() / len(radii_sq))

    if prior is None:
        guess = points.mean(axis=0)
    else:
        guess = np.asanyarray(prior)

    center_result, return_code = leastsq(residuals, guess, xtol=1e-8)

    if return_code not in [1, 2, 3, 4]:
        raise ValueError("Least square fit failed!")

    radii = util.row_norm(points - center_result)
    radius = radii.mean()
    error = np.ptp(radii)
    return center_result, radius, error


def is_nsphere(points):
    """
    Check if a list of points is an nsphere.

    Parameters
    -----------
    points : (n, dimension) float
      Points in space

    Returns
    -----------
    check : bool
      True if input points are on an nsphere
    """
    _center, _radius, error = fit_nsphere(points)
    check = error < tol.merge
    return check
