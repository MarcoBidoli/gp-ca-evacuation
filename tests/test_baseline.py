from gp_ca_evacuation.gp.baseline import (
    crowd_aware_score,
    minimum_distance_score,
)
from gp_ca_evacuation.gp.baseline_trees import (
    compile_score_function,
    create_crowd_aware_tree,
    create_minimum_distance_tree,
)


def test_minimum_distance_score_returns_geodesic_progress():
    assert minimum_distance_score(1.5, 0.75, 0.5, 3.0) == 1.5


def test_crowd_aware_score_penalizes_local_density():
    assert crowd_aware_score(1.5, 0.75, 0.5, 3.0) == 1.125


def test_compiled_baseline_trees_produce_expected_scores():
    minimum_score = compile_score_function(create_minimum_distance_tree())
    crowd_score = compile_score_function(create_crowd_aware_tree())

    assert minimum_score(1.5, 0.75, 0.5, 3.0) == 1.5
    assert crowd_score(1.5, 0.75, 0.5, 3.0) == 1.125
