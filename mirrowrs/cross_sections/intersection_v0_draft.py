from collections import defaultdict, deque

import numpy as np
from shapely.strtree import STRtree

from mirrowrs.cross_sections.smoothing_v0_draft import smooth_cross_section_angles, get_line_angle


def angular_difference(a, b):
    """
    Smallest signed angular difference between two orientations.

    Orientations are periodic over pi.
    Returns values in [-pi/2, pi/2].
    """
    return 0.5 * np.arctan2(
        np.sin(2 * (a - b)),
        np.cos(2 * (a - b))
    )


def create_cross_section(center, angle, length):
    """
    Create a cross-section centred on a point.

    Parameters
    ----------
    center : shapely.geometry.Point
    angle : float
        Orientation in radians.
    length : float
        Total cross-section length.

    Returns
    -------
    shapely.geometry.LineString
    """

    dx = length / 2 * np.cos(angle)
    dy = length / 2 * np.sin(angle)

    return LineString([
        (center.x - dx, center.y - dy),
        (center.x + dx, center.y + dy)
    ])


def find_intersections(cross_sections):
    """
    Identify all pairs of intersecting cross-sections.

    Parameters
    ----------
    cross_sections : list of LineString

    Returns
    -------
    intersections : dict
        Dictionary where keys are cross-section indices
        and values are lists of intersecting indices.
    """

    n = len(cross_sections)

    intersections = defaultdict(list)

    tree = STRtree(cross_sections)

    for i, cs in enumerate(cross_sections):

        # Query potentially intersecting geometries
        candidates = tree.query(cs)

        for j in candidates:

            j = int(j)

            # Avoid self-intersections and duplicate pairs
            if j <= i:
                continue

            if cs.intersects(cross_sections[j]):
                intersections[i].append(j)
                intersections[j].append(i)

    return dict(intersections)


def get_intersection_groups(intersections):
    """
    Identify connected groups of intersecting cross-sections.

    Returns
    -------
    groups : list of lists
        Each list contains indices of cross-sections
        belonging to the same intersection group.
    """

    visited = set()
    groups = []

    for start in intersections:

        if start in visited:
            continue

        group = []
        queue = deque([start])

        visited.add(start)

        while queue:

            current = queue.popleft()
            group.append(current)

            for neighbour in intersections[current]:

                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append(neighbour)

        groups.append(group)

    return groups


def generate_candidate_angles(
        base_angle,
        alternative_angles,
        margin=np.deg2rad(5),
        n_candidates=21
):
    """
    Generate candidate orientations around the original angle.

    Parameters
    ----------
    base_angle : float
        Original smoothed orientation in radians.

    alternative_angles : array-like
        Orientations obtained using different dx values.

    margin : float
        Additional angular search margin on both sides.

    n_candidates : int
        Number of regularly spaced candidate orientations.

    Returns
    -------
    candidates : ndarray
        Candidate orientations in radians.
    """

    alternative_angles = np.asarray(alternative_angles)

    # Calculate deviations relative to the original orientation
    deviations = angular_difference(
        alternative_angles,
        base_angle
    )

    # Determine search interval
    lower = np.min(deviations) - margin
    upper = np.max(deviations) + margin

    # Generate candidate deviations
    candidate_deviations = np.linspace(
        lower,
        upper,
        n_candidates
    )

    # Include original orientation
    candidate_deviations = np.append(
        candidate_deviations,
        0.0
    )

    # Reconstruct candidate orientations
    candidates = base_angle + candidate_deviations

    # Remove duplicates
    candidates = np.unique(np.round(candidates, 10))

    return candidates


def evaluate_candidate(
        candidate_angle,
        base_angle,
        expected_angle,
        neighbour_indices,
        current_angles,
        expected_angles,
        w1=1.0,
        w2=1.0
):
    """
    Evaluate angular deviation and local smoothness.

    Returns
    -------
    cost : float
    """

    # Criterion 1: Deviation from original smoothed angle
    deviation = angular_difference(
        candidate_angle,
        base_angle
    )

    J1 = deviation ** 2

    # Criterion 2: Smoothness of angular deviations
    candidate_residual = angular_difference(
        candidate_angle,
        expected_angle
    )

    J2 = 0.0

    for j in neighbour_indices:
        neighbour_residual = angular_difference(
            current_angles[j],
            expected_angles[j]
        )

        diff = angular_difference(
            candidate_residual,
            neighbour_residual
        )

        J2 += diff ** 2

    return w1 * J1 + w2 * J2


def optimize_cross_sections(
        centers,
        lengths,
        smoothed_angles,
        expected_angles,
        alternative_angles,
        margin=np.deg2rad(5),
        n_candidates=21,
        w1=1.0,
        w2=1.0
):
    """
    Optimize cross-section orientations to eliminate intersections
    while preserving smooth transitions.

    Parameters
    ----------
    centers : list of Point
        Computation node positions.

    lengths : ndarray
        Cross-section lengths.

    smoothed_angles : ndarray
        Original smoothed orientations.

    expected_angles : ndarray
        Expected orientations calculated from the centreline.

    alternative_angles : ndarray, shape (n_dx, n_nodes)
        Smoothed orientations obtained using different dx values.

    margin : float
        Angular margin around the alternative orientations.

    n_candidates : int
        Number of candidate orientations.

    w1, w2 : float
        Objective function weights.

    Returns
    -------
    optimized_angles : ndarray
    optimized_cross_sections : list of LineString
    report : dict
    """

    n = len(centers)

    smoothed_angles = np.asarray(smoothed_angles)
    expected_angles = np.asarray(expected_angles)
    lengths = np.asarray(lengths)
    alternative_angles = np.asarray(alternative_angles)

    if not (
            len(smoothed_angles) == len(expected_angles)
            == len(lengths) == n
    ):
        raise ValueError("Input arrays must have matching lengths.")

    if alternative_angles.ndim != 2:
        raise ValueError(
            "alternative_angles must have shape (n_dx, n_nodes)."
        )

    if alternative_angles.shape[1] != n:
        raise ValueError(
            "alternative_angles must have one column per node."
        )

    # --------------------------------------------------
    # 1. Generate initial cross-sections
    # --------------------------------------------------

    original_sections = [
        create_cross_section(
            centers[i],
            smoothed_angles[i],
            lengths[i]
        )
        for i in range(n)
    ]

    # --------------------------------------------------
    # 2. Identify intersections
    # --------------------------------------------------

    intersections = find_intersections(original_sections)

    # Store initial intersection counts
    initial_counts = np.zeros(n, dtype=int)

    for i, neighbours in intersections.items():
        initial_counts[i] = len(neighbours)

    # --------------------------------------------------
    # 3. Identify problematic groups
    # --------------------------------------------------

    groups = get_intersection_groups(intersections)

    # Initially accept all non-problematic sections
    optimized_angles = smoothed_angles.copy()

    accepted = set(range(n)) - set(intersections.keys())

    unresolved = set()

    # --------------------------------------------------
    # 4. Process each intersection group
    # --------------------------------------------------

    for group in groups:

        # Process most constrained sections first
        processing_order = sorted(
            group,
            key=lambda i: (
                -initial_counts[i],
                i
            )
        )

        for i in processing_order:

            # Generate candidate orientations
            candidates = generate_candidate_angles(
                base_angle=smoothed_angles[i],
                alternative_angles=alternative_angles[:, i],
                margin=margin,
                n_candidates=n_candidates
            )

            valid_candidates = []

            # Neighbours along the river
            neighbour_indices = [
                j for j in (i - 1, i + 1)
                if 0 <= j < n
            ]

            # --------------------------------------------------
            # Test every candidate
            # --------------------------------------------------

            for candidate in candidates:

                candidate_section = create_cross_section(
                    centers[i],
                    candidate,
                    lengths[i]
                )

                # Check against all currently accepted sections
                has_intersection = False

                for j in accepted:

                    if candidate_section.intersects(
                            original_sections[j]
                            if j not in group
                            else create_cross_section(
                                centers[j],
                                optimized_angles[j],
                                lengths[j]
                            )
                    ):
                        has_intersection = True
                        break

                if has_intersection:
                    continue

                # Calculate objective function
                cost = evaluate_candidate(
                    candidate_angle=candidate,
                    base_angle=smoothed_angles[i],
                    expected_angle=expected_angles[i],
                    neighbour_indices=neighbour_indices,
                    current_angles=optimized_angles,
                    expected_angles=expected_angles,
                    w1=w1,
                    w2=w2
                )

                valid_candidates.append((candidate, cost))

            # --------------------------------------------------
            # Select best valid candidate
            # --------------------------------------------------

            if valid_candidates:

                best_angle, best_cost = min(
                    valid_candidates,
                    key=lambda x: x[1]
                )

                optimized_angles[i] = best_angle

            else:

                # No valid alternative: retain original angle
                optimized_angles[i] = smoothed_angles[i]

                unresolved.add(i)

            # Add cross-section to accepted geometry
            accepted.add(i)

    # --------------------------------------------------
    # 5. Reconstruct final geometry
    # --------------------------------------------------

    optimized_cross_sections = [
        create_cross_section(
            centers[i],
            optimized_angles[i],
            lengths[i]
        )
        for i in range(n)
    ]

    # --------------------------------------------------
    # 6. Final validation
    # --------------------------------------------------

    final_intersections = find_intersections(
        optimized_cross_sections
    )

    report = {
        "initial_intersections": intersections,
        "initial_counts": initial_counts,
        "groups": groups,
        "unresolved": sorted(unresolved),
        "final_intersections": final_intersections,
        "n_initial_intersections": sum(initial_counts) // 2,
        "n_final_intersections": sum(
            len(v) for v in final_intersections.values()
        ) // 2
    }

    return (
        optimized_angles,
        optimized_cross_sections,
        report
    )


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

    dx_values = [60, 100, 150, 200]

    all_smoothed_angles_test = []
    expected_angles_test = None

    for dx in dx_values:

        smoothed, details = smooth_cross_section_angles(
            centerline=centerline_test,
            node_positions=nodes_test,
            cross_section_angles=angles_test,
            dx=dx,
            sigma=1.0,
            return_details=True
        )

        all_smoothed_angles_test.append(smoothed)

        # Keep one reference set of expected orientations
        if dx == 100:
            expected_angles_test = details["expected_angles"]

    alternative_angles_test = np.vstack(all_smoothed_angles_test)

    lengths_test = np.array([
        cs.length for cs in cross_sections_test
    ])

    optimized_angles, optimized_sections, report = (
        optimize_cross_sections(
            centers=nodes_test,
            lengths=lengths_test,
            smoothed_angles=all_smoothed_angles_test[1],  # dx=100
            expected_angles=expected_angles_test,
            alternative_angles=alternative_angles_test,
            margin=np.deg2rad(5),
            n_candidates=21,
            w1=1.0,
            w2=1.0
        )
    )

    print("Initial intersections:",
          report["n_initial_intersections"])

    print("Final intersections:",
          report["n_final_intersections"])

    print("Unresolved cross-sections:",
          report["unresolved"])

    print("Intersection groups:",
          report["groups"])

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 5))

    x = np.arange(len(optimized_angles))

    ax.plot(
        x,
        np.rad2deg(all_smoothed_angles_test[1]),
        label="Original smoothed",
        marker="o",
        markersize=3
    )

    ax.plot(
        x,
        np.rad2deg(optimized_angles),
        label="Optimized",
        marker=".",
        markersize=5
    )

    ax.set_xlabel("Computation node")
    ax.set_ylabel("Cross-section orientation (degrees)")
    ax.legend()
    ax.grid()

    plt.show()