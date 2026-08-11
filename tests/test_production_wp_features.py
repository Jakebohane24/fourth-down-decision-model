from src.production_models import scoring_state_index


def test_scoring_state_index_boundaries_and_sign():
    expected = {
        0: 0.0,
        1: 1.0,
        3: 1.0,
        4: 2.0,
        8: 2.0,
        9: 3.0,
        11: 3.0,
        12: 4.0,
        15: 4.0,
        16: 16 / 3.5,
        -8: -2.0,
        -16: -16 / 3.5,
    }
    for margin, value in expected.items():
        assert scoring_state_index(margin) == value
