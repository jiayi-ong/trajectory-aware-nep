"""Tests for nep_data.typology: segments, rule strata, CLARA, best-match agreement and Jaccard stability (DR-09)."""
import numpy as np
import pandas as pd
import pytest

from nep_data.typology import best_match_agreement, clara, cluster_jaccards, nearest_medoid, rule_strata, segment_numbers


def test_segments_count_cuts_within_each_stream():
    stream = pd.Series([1, 1, 1, 1, 2, 2])
    cut = pd.Series([False, True, False, True, True, False])
    assert segment_numbers(stream, cut).tolist() == [0, 1, 1, 2, 1, 1]


def test_rule_strata_follow_the_five_way_rule():
    strata = rule_strata(length=pd.Series([3, 1, 1, 2, 2, 0]),
                         return_present=pd.Series([False, False, True, False, True, False]),
                         opener=pd.Series([True, False, False, False, False, False]), multi_min=2)
    assert strata.tolist() == ["opener", "single", "single + return", "multi", "multi + return", "single"]


def test_clara_recovers_two_separated_groups():
    rng = np.random.default_rng(0)
    points = np.vstack([rng.uniform(0.0, 0.2, size=(60, 2)), rng.uniform(0.8, 1.0, size=(60, 2))])
    medoids, labels = clara(points, [False, False], k=2, n_samples=3, sample_size=40, seed=1)
    assert len(medoids) == 2
    assert len(set(labels[:60])) == 1 and len(set(labels[60:])) == 1 and labels[0] != labels[60]


def test_nearest_medoid_places_new_points():
    medoid_points = np.array([[0.0, 0.0], [1.0, 1.0]])
    assert nearest_medoid(np.array([[0.1, 0.2], [0.9, 0.7]]), medoid_points, [False, False]).tolist() == [0, 1]


def test_best_match_agreement_ignores_label_names():
    a = np.array([0, 0, 1, 1, 2, 2])
    b = np.array(["x", "x", "y", "y", "z", "y"])
    assert best_match_agreement(a, b) == pytest.approx(5 / 6)


def test_cluster_jaccards_take_the_best_match_per_reference_cluster():
    reference = np.array([0, 0, 0, 1, 1, 1])
    other = np.array([5, 5, 6, 6, 6, 6])
    # cluster 0 = {0,1,2}: best is {0,1} with Jaccard 2/3; cluster 1 = {3,4,5}: best is {2,3,4,5} with 3/4.
    assert cluster_jaccards(reference, other) == pytest.approx([2 / 3, 3 / 4])
