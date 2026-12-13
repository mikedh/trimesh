"""
nsphere.py
--------------

Functions for fitting and minimizing nspheres:
circles, spheres, hyperspheres, etc.
"""

import numpy as np

from . import util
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

    Uses the fact that the minimum n- sphere will be centered at the
    circumcenter of one face of the furthest site Delaunay triangulation,
    which is n*log(n) but should be pretty fast due to using the
    scipy/qhull implementations of convex hulls and triangulations.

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
    # since we are computing the furthest site triangulation this reduces
    # the input complexity substantially and returns the same value
    try:
        # meshes, point clouds and scenes cache their hull mesh
        hull = obj.convex_hull
        points, normals = hull.vertices, hull.face_normals
        offsets = -(normals * hull.triangles[:, 0]).sum(axis=1)
    except (AttributeError, spatial.QhullError):
        points = np.asanyarray(getattr(obj, "vertices", obj), dtype=np.float64)
        try:
            hull = spatial.ConvexHull(points)
        except spatial.QhullError:
            # flat points: solve in the smaller subspace they span
            origin = points.mean(axis=0)
            _, singular, axes = np.linalg.svd(points - origin, full_matrices=False)
            axes = axes[:-1][singular[:-1] > singular[0] * tol.merge]
            # one point or a line is centered between its extremes
            center = (points.min(axis=0) + points.max(axis=0)) / 2
            if len(axes) > 1:
                center = origin + minimum_nsphere((points - origin) @ axes.T)[0] @ axes
            return center, util.row_norm(points - center).max()
        points = hull.points[hull.vertices]
        normals, offsets = hull.equations[:, :-1], hull.equations[:, -1]

    # we are scaling the mesh to a unit cube
    # this used to pass qhull_options 'QbB' to Voronoi however this had a bug somewhere
    # to avoid this we scale to a unit cube ourselves inside this function
    points_origin = points.min(axis=0)
    points_scale = np.ptp(points, axis=0).min()
    points = (points - points_origin) / points_scale

    # if all of the points are on an n-sphere already the triangulation
    # will fail so we check a least squares fit before bothering with it
    fit_C, fit_R, fit_E = fit_nsphere(points)
    fit_distance = ((points - fit_C) ** 2).sum(axis=1)
    # return fit radius and center to global scale
    fit_R = np.sqrt(fit_distance.max()) * points_scale
    fit_C = (fit_C * points_scale) + points_origin

    # points on an n-sphere are only its minimum if their hull holds the center
    plane_distance = normals @ fit_C + offsets
    if fit_E < tol.merge and (plane_distance <= tol.merge * points_scale).all():
        return fit_C, fit_R

    # half of any real pair distance is no bigger than the answer
    far = points[fit_distance.argmax()]
    radius_low = np.sqrt(((points - far) ** 2).sum(axis=1).max()) / 2

    dimension = points.shape[1]
    # the furthest-site Delaunay is dual to the furthest-site Voronoi
    # the points that touch the smallest ball always form one face
    # (edge, triangle, tetrahedron...) of one of these simplices
    if len(points) == dimension + 1:
        # a single simplex is too few points for qhull to triangulate
        simplices = np.arange(dimension + 1)[None]
    else:
        try:
            simplices = spatial.Delaunay(points, furthest_site=True).simplices
        except spatial.QhullError:
            # qhull can't triangulate points that are nearly all on one sphere
            simplices = spatial.Delaunay(
                points, furthest_site=True, qhull_options="QJ"
            ).simplices
    # the touching face holds its center, so two of its corners make
    # a right or wider angle there and are at least sqrt(2) * radius apart
    pair_a, pair_b = np.triu_indices(dimension + 1, 1)
    span = points[simplices[:, pair_a]] - points[simplices[:, pair_b]]
    longest = (span**2).sum(axis=2).max(axis=1)
    simplices = simplices[longest >= 2 * radius_low**2 * (1 - tol.zero)]

    # each row picks one face of a simplex: bit `i` set means use corner `i`
    # a ball touches at least two points so skip rows with fewer bits
    corners = np.arange(dimension + 1)
    use = (np.arange(2 ** (dimension + 1))[:, None] >> corners & 1).astype(bool)
    use = use[use.sum(axis=1) > 1]
    # fill unused slots with the first used corner so every face
    # has the same number of points and a repeat adds nothing
    face_index = np.where(use, corners, use.argmax(axis=1)[:, None])
    index = simplices[:, face_index].reshape(-1, dimension + 1)

    # the center of the circle through a face is `first + weights @ edges`
    # where every corner is the same distance away: `gram @ weights = length / 2`
    edges = points[index[:, 1:]] - points[index[:, :1]]
    gram = edges @ edges.transpose(0, 2, 1)
    # the diagonal of `gram` is each edge's squared length
    diagonal = np.arange(dimension)
    length = gram[:, diagonal, diagonal]
    # repeated corners have zero-length edges: a 1 on the diagonal
    # gives them zero weight, and a tiny relative bump keeps flat faces solvable
    gram[:, diagonal, diagonal] = length * (1 + tol.zero) + (length == 0)
    weights = np.linalg.solve(gram, 0.5 * length[..., None])[..., 0]
    offset = (weights[:, None, :] @ edges)[:, 0]

    # only a center inside its own face can be the smallest ball for that face
    # every such ball is no bigger than the answer, and the true support face
    # is one of them, so the biggest one is the smallest enclosing ball
    inside = (weights.min(axis=1) > -tol.zero) & (weights.sum(axis=1) < 1 + tol.zero)
    best = ((offset**2).sum(axis=1) * inside).argmax()

    # return to global scale, using the real farthest point for the radius
    center_v = points[index[best, 0]] + offset[best]
    radius_v = np.sqrt(((points - center_v) ** 2).sum(axis=1).max()) * points_scale
    center_v = (center_v * points_scale) + points_origin

    if radius_v > fit_R:
        return fit_C, fit_R

    return center_v, radius_v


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
