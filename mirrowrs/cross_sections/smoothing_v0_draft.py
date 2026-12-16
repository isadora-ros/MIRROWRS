import numpy as np

from shapely.geometry import LineString, Point
from scipy.ndimage import gaussian_filter1d


def get_line_angle(line):
    """
    Calculate orientation of a LineString in radians.
    """

    coords = np.asarray(line.coords)

    dx = coords[-1, 0] - coords[0, 0]
    dy = coords[-1, 1] - coords[0, 1]

    return np.arctan2(dy, dx)


def smooth_cross_section_angles(
    centerline,
    node_positions,
    cross_section_angles,
    dx=100,
    sigma=1.0,
    mode="nearest",
    return_details=False
):
    """
    Smooth cross-section orientations using the centreline geometry
    as a reference.

    Parameters
    ----------
    centerline : shapely.geometry.LineString
        River centreline in a projected metric CRS.

    node_positions : array-like
        Positions of computation nodes along the centreline (in meters).
        Can be:
            - Distances along the LineString (float array).
            - Shapely Point objects.

    cross_section_angles : array-like
        Existing cross-section orientations in radians.

    dx : float, default=100
        Total distance used to estimate the local centreline tangent.
        The tangent is estimated between positions s-dx/2 and s+dx/2.

    sigma : float, default=1.0
        Standard deviation of the Gaussian smoothing filter,
        expressed in number of computation nodes.

    mode : str, default="nearest"
        Boundary handling mode for scipy.ndimage.gaussian_filter1d.

    return_details : bool, default=False
        If True, also returns intermediate results.

    Returns
    -------
    smoothed_angles : ndarray
        Smoothed cross-section orientations in radians,
        expressed between 0 and pi.

    details : dict, optional
        Intermediate calculations, if return_details=True.
    """

    # --------------------------------------------------
    # 1. Convert node positions to distances along line
    # --------------------------------------------------

    if len(node_positions) == 0:
        raise ValueError("No computation nodes provided.")

    if isinstance(node_positions[0], Point):
        distances = np.array([
            centerline.project(point)
            for point in node_positions
        ])
    else:
        distances = np.asarray(node_positions, dtype=float)

    angles = np.asarray(cross_section_angles, dtype=float)

    if len(distances) != len(angles):
        raise ValueError(
            "node_positions and cross_section_angles "
            "must have the same length."
        )

    if np.any(~np.isfinite(angles)):
        raise ValueError("cross_section_angles must be finite.")

    if dx <= 0:
        raise ValueError("dx must be positive.")

    if sigma < 0:
        raise ValueError("sigma cannot be negative.")

    # --------------------------------------------------
    # 2. Calculate centreline tangent at each node
    # --------------------------------------------------

    expected_angles = np.zeros(len(distances))

    for i, s in enumerate(distances):

        # Positions before and after the computation node
        s1 = max(0, s - dx / 2)
        s2 = min(centerline.length, s + dx / 2)

        p1 = centerline.interpolate(s1)
        p2 = centerline.interpolate(s2)

        # Local tangent
        tangent_angle = np.arctan2(
            p2.y - p1.y,
            p2.x - p1.x
        )

        # Expected cross-section orientation
        expected_angles[i] = tangent_angle + np.pi / 2

    # --------------------------------------------------
    # 3. Calculate angular deviations
    # --------------------------------------------------

    # Angular difference, accounting for pi periodicity
    deviations = 0.5 * np.arctan2(
        np.sin(2 * (angles - expected_angles)),
        np.cos(2 * (angles - expected_angles))
    )

    # --------------------------------------------------
    # 4. Smooth angular deviations
    # --------------------------------------------------

    # Unwrap angles to avoid discontinuities
    deviations_unwrapped = np.unwrap(2 * deviations) / 2

    if sigma > 0:
        deviations_smoothed = gaussian_filter1d(
            deviations_unwrapped,
            sigma=sigma,
            mode=mode
        )
    else:
        deviations_smoothed = deviations_unwrapped.copy()

    # --------------------------------------------------
    # 5. Reconstruct cross-section orientations
    # --------------------------------------------------

    smoothed_angles = expected_angles + deviations_smoothed

    # Normalize orientations between 0 and pi
    smoothed_angles = np.mod(smoothed_angles, np.pi)

    # --------------------------------------------------
    # Return results
    # --------------------------------------------------

    if return_details:

        details = {
            "distances": distances,
            "expected_angles": expected_angles,
            "deviations": deviations,
            "deviations_smoothed": deviations_smoothed,
            "original_angles": np.mod(angles, np.pi),
            "smoothed_angles": smoothed_angles
        }

        return smoothed_angles, details

    return smoothed_angles


if __name__ == "__main__":

    from shapely.geometry import LineString, Point

    # Example usage
    centerline_test = LineString([(0, 0), (100, 0), (200, 100), (300, 100)])
    nodes_test = [Point(50, 0), Point(150, 50), Point(250, 100)]
    cross_sections_test = [
        LineString([(50, -10), (50, 10)]),
        LineString([(150, 40), (150, 60)]),
        LineString([(250, 90), (250, 110)])
    ]
    angles_test = np.array([
        get_line_angle(cs)
        for cs in cross_sections_test
    ])

    results = {}

    for dx in [60, 100, 150, 200]:

        smoothed, details = smooth_cross_section_angles(
            centerline=centerline_test,
            node_positions=nodes_test,
            cross_section_angles=angles_test,
            dx=dx,
            sigma=1.0,
            return_details=True
        )

        results[dx] = smoothed


