import numpy as np

from robotics_auto_vehi_sim.ml.preprocessing import engineer_features, interpolate_invalid_readings


def test_interpolate_invalid_readings_replaces_zeros():
    scan = [1.0, 0.0, 0.0, 4.0]
    cleaned = interpolate_invalid_readings(scan)
    assert np.all(cleaned > 0.0)
    assert cleaned[1] > 1.0
    assert cleaned[2] < 4.0


def test_engineer_features_matches_expected_count():
    scan_matrix = np.ones((3, 360), dtype=float)
    features, names = engineer_features(scan_matrix)
    assert features.shape == (3, 369)
    assert len(names) == 369

