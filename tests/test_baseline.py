from gp_ca_evacuation.gp.baseline import (
    crowd_aware_score,
    minimum_distance_score,
)


def test_minimum_distance_score_returns_geodesic_progress():
    assert minimum_distance_score(1.5, 0.75, 0.5, 3.0) == 1.5


def test_crowd_aware_score_penalizes_local_density():
    assert crowd_aware_score(1.5, 0.75, 0.5, 3.0) == 1.125
