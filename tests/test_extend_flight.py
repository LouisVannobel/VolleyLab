import numpy as np

from volley.extend_flight import extend


def example(n=42):
    mats = [
        np.array([[1.0, 0.0, k * 3], [0.0, 1.0, -k], [0.0, 0.0, 1.0]]) for k in range(n)
    ]
    raw = [[180.0 + k * 14, 150.0 + 0.5 * (k - 16) ** 2 - k, 0.35] for k in range(n)]
    seed = [p if 13 <= k <= 22 else None for k, p in enumerate(raw)]
    return raw, seed, mats, [[] for _ in raw]


def test_extensions_use_current_pixels_and_stabilise_the_camera():
    raw, seed, mats, empty = example()
    peaks = [[p] for p in raw]
    peaks[6] = []
    peaks[8] = [[raw[8][0] + 1.5, raw[8][1], 0.36]]
    out = extend(seed, mats, empty, peaks)
    assert out[6] is None
    assert out[8] == peaks[8][0] and out[8] != raw[8]
    assert all(out[i] == raw[i] for i in [3, 5, 9, 13, 22, 23, 30, 35])
    assert all(p is None for p in out[36:])
    assert seed[9] is None and seed[30] is None


def test_occlusion_or_failed_registration_stops_search():
    raw, seed, mats, empty = example()
    peaks = [[p] for p in raw]
    mats[9] = None
    peaks[26:30] = [[]] * 4
    out = extend(seed, mats, empty, peaks)
    assert not any(out[:10]) and out[10]
    assert not any(out[26:]) and out[25]


def test_two_detections_and_a_distant_third_cannot_confirm_a_free_end():
    raw, seed, mats, empty = example()
    peaks = [
        [p] if i in (23, 24, 28) else [[p[0], p[1] + 35, 0.99]]
        for i, p in enumerate(raw)
    ]
    assert extend(seed, mats, empty, peaks) == seed
    assert extend(seed, mats, empty, empty) == seed


def test_missing_frame_between_agreeing_observations_can_be_measured():
    raw, seed, mats, empty = example()
    seed[24] = raw[24]
    peaks = [[] for _ in raw]
    peaks[23] = [raw[23]]
    assert extend(seed, mats, empty, peaks)[23] == raw[23]
    seed[24] = [raw[24][0], raw[24][1] + 40, 0.91]
    assert extend(seed, mats, empty, peaks)[23] is None


def test_do_not_extend_an_arc_seed_over_a_camera_cut():
    raw, seed, mats, empty = example()
    mats[17] = None
    seed[17] = None
    assert extend(seed, mats, empty, [[p] for p in raw]) == seed
