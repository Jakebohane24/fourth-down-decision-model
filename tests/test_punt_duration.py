from scripts.calculate_punt_duration_representatives import rounded_second


def test_punt_duration_uses_half_up_rounding():
    assert rounded_second(7.49) == 7
    assert rounded_second(7.50) == 8
