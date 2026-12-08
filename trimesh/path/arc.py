from dataclasses import dataclass

import numpy as np

from .. import util
from ..constants import res_path as res
from ..constants import tol_path as tol
from ..typed import ArrayLike, NDArray, Number, float64

# floating point zero
_TOL_ZERO = 1e-12


@dataclass
class ArcInfo:
    # What is the radius of the circular arc?
    radius: float

    # what is the center of the circular arc
    # it is either 2D or 3D depending on input.
    center: NDArray[float64]

    # what is the 3D normal vector of the plane the arc lies on
    normal: NDArray[float64] | None = None

    # what is the starting and ending angle of the arc.
    angles: NDArray[float64] | None = None

    # what is the angular span of this circular arc.
    span: Number | None = None

    def __getitem__(self, item):
        # add for backwards compatibility
        return getattr(self, item)


def arc_center(
    points: ArrayLike, return_normal: bool = True, return_angle: bool = True
) -> ArcInfo:
    """
    Given three points on a 2D or 3D arc find the center,
    radius, normal, and angular span.

    Parameters
    ---------
    points : (3, dimension) float
      Points in space, where dimension is either 2 or 3
    return_normal : bool
      If True calculate the 3D normal unit vector
    return_angle : bool
      If True calculate the start and stop angle and span

    Returns
    ---------
    info
      Arc center, radius, and other information.
    """
    points = np.asanyarray(points, dtype=np.float64)
    # compute relative to a point on the arc so results are stable under translation
    origin = points[1]
    points = points - origin

    # get the non-unit vectors of the three points
    vectors = points[[2, 0, 1]] - points[[1, 2, 0]]
    # we need both the squared row sum and the non-squared
    abc2 = np.dot(vectors**2, [1] * points.shape[1])
    # same as np.linalg.norm(vectors, axis=1)
    abc = np.sqrt(abc2)

    # perform radius calculation scaled to shortest edge
    # to avoid precision issues with small or large arcs
    scale = abc.min()
    # get the edge lengths scaled to the smallest
    edges = abc / scale
    # half the total length of the edges
    half = edges.sum() / 2.0
    # check the denominator for the radius calculation
    denom = half * np.prod(half - edges)
    if denom < tol.merge:
        raise ValueError("arc is colinear!")
    # find the radius and scale back after the operation
    radius = scale * ((np.prod(edges) / 4.0) / np.sqrt(denom))

    # use a barycentric approach to get the center
    ba2 = (abc2[[1, 2, 0, 0, 2, 1, 0, 1, 2]] * [1, 1, -1, 1, 1, -1, 1, 1, -1]).reshape(
        (3, 3)
    ).sum(axis=1) * abc2
    center = points.T.dot(ba2) / ba2.sum()

    if tol.strict:
        # all points should be at the calculated radius from center
        assert util.allclose(
            np.linalg.norm(points - center, axis=1) / radius, 1.0, tol.zero
        )

    # start with initial results
    result = {"center": center + origin, "radius": radius}
    if return_normal:
        if points.shape == (3, 2):
            # for 2D arcs still use the cross product so that
            # the sign of the normal vector is consistent
            result["normal"] = util.unitize(
                np.cross(np.append(-vectors[1], 0), np.append(vectors[2], 0))
            )
        else:
            # otherwise just take the cross product
            result["normal"] = util.unitize(np.cross(-vectors[1], vectors[2]))

    if return_angle:
        # vectors from points on arc to center point
        vector = util.unitize(points - center)
        edge_direction = np.diff(points, axis=0)
        # the angle between the first and last unit vector, exact at every
        # angle where an arccos of their dot product loses half its digits
        angle = 2.0 * np.arctan2(
            np.linalg.norm(vector[0] - vector[2]), np.linalg.norm(vector[0] + vector[2])
        )
        # if the angle is nonzero and vectors are opposite direction
        # it means we have a long arc rather than the short path
        if abs(angle) > _TOL_ZERO and np.dot(*edge_direction) < 0.0:
            angle = (np.pi * 2) - angle
        # convoluted angle logic
        angles = np.arctan2(*vector[:, :2].T[::-1]) + np.pi * 2
        angles_sorted = np.sort(angles[[0, 2]])
        reverse = angles_sorted[0] < angles[1] < angles_sorted[1]
        angles_sorted = angles_sorted[:: (1 - int(not reverse) * 2)]
        result["angles"] = angles_sorted
        result["span"] = angle

    return ArcInfo(**result)


def discretize_arc(points, close=False, scale=1.0):
    """
    Returns a version of a three point arc consisting of
    line segments.

    Parameters
    ---------
    points : (3, d) float
      Points on the arc where d in [2,3]
    close :  boolean
      If True close the arc into a circle
    scale : float
      What is the approximate overall drawing scale
      Used to establish order of magnitude for precision

    Returns
    ---------
    discrete : (m, d) float
      Connected points in space
    """
    # make sure points are (n, 3)
    points, is_2D = util.stack_3D(points, return_2D=True)
    # find the center of the points
    try:
        # try to find the center from the arc points
        center_info = arc_center(points)
    except BaseException:
        # if we hit an exception return a very bad but
        # technically correct discretization of the arc
        if is_2D:
            return points[:, :2]
        return points

    center, R, N, angle = (
        center_info.center,
        center_info.radius,
        center_info.normal,
        center_info.span,
    )

    # if requested, close arc into a circle
    if close:
        angle = np.pi * 2

    # the number of facets for the arc
    # which is the maximum of angle and linear criteria
    count = max(angle / res.seg_angle, (R * angle) / (res.seg_frac * scale))

    # force at LEAST 4 points for the arc
    # otherwise the endpoints will diverge
    count = int(np.ceil(np.clip(count, 4, np.inf)))

    V1 = util.unitize(points[0] - center)
    V2 = util.unitize(np.cross(-N, V1))
    # angle spacing
    t = np.linspace(0.0, angle, count).reshape((-1, 1))

    # apply the vector formula
    discrete = (np.cos(t) * V1 + np.sin(t) * V2) * R + center

    if close:
        # snap closed circles to exactly float-equal
        discrete[-1] = discrete[0]
    else:
        # snap the discrete result to exact control points
        discrete[[0, -1]] = points[[0, -1]]

    # clip to the dimension of input
    discrete = discrete[:, : (3 - is_2D)]

    return discrete


def to_threepoint(center, radius, angles=None):
    """
    For 2D arcs, given a center and radius convert them to three
    points on the arc.

    Parameters
    -----------
    center : (2,) float
      Center point on the plane
    radius : float
      Radius of arc
    angles : (2,) float
      Angles in radians for start and end angle
      if not specified, will default to (0.0, pi)

    Returns
    ----------
    three : (3, 2) float
      Arc control points
    """
    # if no angles provided assume we want a half circle
    if angles is None:
        angles = [0.0, np.pi]
    # force angles to float64
    angles = np.asanyarray(angles, dtype=np.float64)
    if angles.shape != (2,):
        raise ValueError("angles must be (2,)!")
    # provide the wrap around
    if angles[1] < angles[0]:
        angles[1] += np.pi * 2

    center = np.asanyarray(center, dtype=np.float64)
    if center.shape != (2,):
        raise ValueError("only valid on 2D arcs!")

    # turn the angles of [start, end]
    # into [start, middle, end]
    angles = np.array([angles[0], angles.mean(), angles[1]], dtype=np.float64)
    # turn angles into (3, 2) points
    three = (np.column_stack((np.cos(angles), np.sin(angles))) * radius) + center

    return three


def arc_bounds(three: ArrayLike, closed: ArrayLike) -> NDArray[float64]:
    """
    Exact axis aligned bounding boxes of 2D or 3D three point arcs.

    Parameters
    -----------
    three : (n, 3, dimension) float
      Start, middle and end point of each arc
    closed : (n,) bool
      Which arcs are full circles

    Returns
    -----------
    bounds : (n, 2, dimension) float
      The (min, max) corners of each arc's AABB
    """
    three = np.asanyarray(three, dtype=np.float64)
    dimension = three.shape[-1]
    three = three.reshape((-1, 3, dimension))
    # treat a 2D arc as a 3D arc lying flat at Z=0 so one formula handles both
    # the axes are (arc, point, coordinate) so fill the first `dimension` coordinates
    padded = np.zeros((len(three), 3, 3), dtype=np.float64)
    padded[:, :, :dimension] = three

    # measure from the middle point: subtracting nearby points first keeps small
    # differences from being rounded away when the coordinates are large
    offset = padded[:, 1]
    start, end = padded[:, 0] - offset, padded[:, 2] - offset

    # the cross product of two vectors in the arc's plane points straight out of
    # that plane and is called the "normal"; with your right thumb along it your
    # fingers curl from start through middle to end. it is written out column by
    # column because `np.cross` is slow on small arrays
    normal = (
        end[:, [1, 2, 0]] * start[:, [2, 0, 1]] - end[:, [2, 0, 1]] * start[:, [1, 2, 0]]
    )
    # squared length of the normal which is zero when the three points are on one line
    square = (normal**2).sum(axis=1, keepdims=True)

    # the center is the point the same distance from all three points; measured
    # from the middle point, solving |c - start| = |c| = |c - end| gives this
    # weighted sum of `start` and `end` where `dot` is their dot product
    start_squared = (start**2).sum(axis=1, keepdims=True)
    end_squared = (end**2).sum(axis=1, keepdims=True)
    dot = (start * end).sum(axis=1, keepdims=True)
    local_center = (
        end_squared * (start_squared - dot) * start
        + start_squared * (end_squared - dot) * end
    ) / (2.0 * square)

    # two perpendicular vectors in the arc's plane that are each one radius long:
    # `radial` points from the center to the start, and `tangent` is `radial`
    # turned a quarter turn in the direction of travel, divided by the length of
    # the normal so it stays one radius long. every point on the circle is
    # `center + cos(t) * radial + sin(t) * tangent` where `t` is the angle
    # traveled from the start
    radial = start - local_center
    tangent = (
        normal[:, [1, 2, 0]] * radial[:, [2, 0, 1]]
        - normal[:, [2, 0, 1]] * radial[:, [1, 2, 0]]
    ) / np.sqrt(square)

    # the angle `t` of the end point: `arctan2` gives -pi to pi and `mod` moves it
    # to 0 to 2*pi, and a closed arc is a full circle
    center_to_end = end - local_center
    sweep = np.mod(
        np.arctan2(
            (center_to_end * tangent).sum(axis=1, keepdims=True),
            (center_to_end * radial).sum(axis=1, keepdims=True),
        ),
        np.pi * 2.0,
    )
    sweep[np.asanyarray(closed, dtype=bool)] = np.pi * 2.0

    # along one axis the circle's coordinate is `center + a * cos(t) + b * sin(t)`
    # with `a` and `b` that axis of `radial` and `tangent`. that sum is a single
    # wave of height `hypot(a, b) = sqrt(a**2 + b**2)` which tops out at the angle
    # `arctan2(b, a)` and bottoms out half a turn (pi) later. so `extent` is how
    # far the circle reaches past its center on each axis, and `peak` is the
    # angle where it gets there
    peak = np.mod(np.arctan2(tangent, radial), np.pi * 2.0)
    extent = np.hypot(radial, tangent)
    # move the center back out of middle-point coordinates
    center = local_center + offset

    # if the arc passes that angle before it ends the circle's top or bottom is
    # on the arc. if it doesn't, the largest or smallest value on that axis is at
    # an end of the arc and the three points include both ends
    lower = np.where(
        np.mod(peak + np.pi, np.pi * 2.0) <= sweep,
        center - extent,
        padded.min(axis=1),
    )
    upper = np.where(peak <= sweep, center + extent, padded.max(axis=1))
    # drop the Z column added for 2D arcs
    return np.stack((lower, upper), axis=1)[:, :, :dimension]
