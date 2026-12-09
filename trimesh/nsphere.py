"""
nsphere.py
--------------

Functions for fitting and minimizing nspheres:
circles, spheres, hyperspheres, etc.
"""

import itertools

import numpy as np

from . import convex, util
from .constants import log, tol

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
    points_origin = points.min(axis=0)
    points_scale = np.ptp(points, axis=0).min()
    points = (points - points_origin) / points_scale

    # if all of the points are on an n-sphere already the voronoi
    # method will fail so we check a least squares fit before
    # bothering to compute the voronoi diagram
    fit_C, fit_R, fit_E = fit_nsphere(points)
    # return fit radius and center to global scale
    fit_R = (((points - fit_C) ** 2).sum(axis=1).max() ** 0.5) * points_scale
    fit_C = (fit_C * points_scale) + points_origin

    if fit_E < 1e-6:
        # points were on an n-sphere so just return fit
        return fit_C, fit_R

    # calculate a furthest site voronoi diagram
    # this will fail if the points are ALL on the surface of
    # the n-sphere but hopefully the least squares check caught those cases
    # , qhull_options='QbB Pp')
    voronoi = spatial.Voronoi(points, furthest_site=True)

    # find the maximum radius^2 point for each of the voronoi vertices
    # this is worst case quite expensive but we have taken
    # convex hull to reduce n for this operation
    # we are doing comparisons on the radius squared then rooting once
    try:
        # cdist is massivly faster than looping or tiling methods
        # although it does create an extremely large intermediate array
        # first, get an order of magnitude memory size estimate
        # a float64 would be 8 bytes per entry plus overhead
        memory_estimate = len(voronoi.vertices) * len(points) * 9
        # if this `cdist` would require more than 4gb of memory fall
        # back to the more memory-efficent but much slower loop
        if memory_estimate > 4e9:
            raise MemoryError
        radii_2 = spatial.distance.cdist(
            voronoi.vertices, points, metric="sqeuclidean"
        ).max(axis=1)
    except MemoryError:
        # log the MemoryError
        log.warning("MemoryError: falling back to slower check!")
        # fall back to a potentially very slow list comprehension
        radii_2 = np.array(
            [((points - v) ** 2).sum(axis=1).max() for v in voronoi.vertices]
        )

    # we want the smallest sphere so take the min of the radii
    radii_idx = radii_2.argmin()

    # return voronoi radius and center to global scale
    radius_v = np.sqrt(radii_2[radii_idx]) * points_scale
    center_v = (voronoi.vertices[radii_idx] * points_scale) + points_origin

    # the minimum sphere may be supported by fewer than `d + 1` points (for
    # example two points on a diameter) and then its center is not a vertex of
    # the diagram, but is the circumcenter of a subset of the points that
    # define a vertex: check all of those subsets for a smaller sphere
    radius_v, center_v = _subset_circumspheres(
        points=points,
        voronoi=voronoi,
        radius=radius_v / points_scale,
        center=(center_v - points_origin) / points_scale,
    )
    radius_v, center_v = (
        radius_v * points_scale,
        center_v * points_scale + points_origin,
    )

    if radius_v > fit_R:
        return fit_C, fit_R

    return center_v, radius_v


def _subset_circumspheres(points, voronoi, radius, center):
    """
    Check the circumspheres of subsets of the points defining each
    vertex of a furthest site voronoi diagram for a smaller sphere
    that contains every point.

    Parameters
    ----------
    points : (n, d) float
      Points used to compute the diagram
    voronoi : scipy.spatial.Voronoi
      Furthest site diagram of `points`
    radius : float
      Radius of the best enclosing sphere found so far
    center : (d,) float
      Center of the best enclosing sphere found so far

    Returns
    ----------
    radius : float
      Radius of the smallest enclosing sphere found
    center : (d,) float
      Center of the smallest enclosing sphere found
    """
    dimension = points.shape[1]
    # the vertices of the region of every point
    regions = [voronoi.regions[r] for r in voronoi.point_region]
    vertex = np.concatenate(regions)
    site = np.repeat(np.arange(len(points)), [len(r) for r in regions])
    # drop vertices at infinity and group the points by vertex
    keep = vertex >= 0
    order = np.argsort(vertex[keep], kind="stable")
    vertex, site = vertex[keep][order], site[keep][order]
    _, count = np.unique(vertex, return_counts=True)
    # only use vertices defined by exactly `d + 1` points
    start = (np.cumsum(count) - count)[count == dimension + 1]
    simplex = site[start[:, None] + np.arange(dimension + 1)]
    # a sphere that misses one of the points furthest from the
    # best center is rejected without checking every point
    far = points[np.argsort(((points - center) ** 2).sum(axis=1))[-32:]]

    for size in range(2, dimension + 1):
        for subset in itertools.combinations(range(dimension + 1), size):
            # circumcenter of each subset inside of its own affine hull
            origin = points[simplex[:, subset[0]]]
            edges = points[simplex[:, subset[1:]]] - origin[:, None, :]
            gram = np.matmul(edges, edges.transpose(0, 2, 1))
            half = (edges**2).sum(axis=2) / 2.0
            try:
                weights = np.linalg.solve(gram, half[..., None])
            except np.linalg.LinAlgError:
                continue
            centers = origin + np.matmul(weights.transpose(0, 2, 1), edges)[:, 0]
            # only a sphere smaller than the best one is useful
            radii = np.linalg.norm(centers - origin, axis=1)
            good = np.isfinite(radii) & (radii < radius)
            centers, radii = centers[good], radii[good]
            good = spatial.distance.cdist(centers, far).max(axis=1) <= radii * (1 + 1e-9)
            if not good.any():
                continue
            centers = centers[good]
            # it has to contain every point
            contain = spatial.distance.cdist(centers, points).max(axis=1)
            best = contain.argmin()
            if contain[best] < radius:
                center, radius = centers[best], contain[best]
    return radius, center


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
