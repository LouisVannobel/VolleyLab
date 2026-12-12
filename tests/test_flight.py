import numpy as np

from benchmarks.sync import FPS, camera, synthetic_rally
from volley import flight
from volley.flight import fit_view
from volley.geometry import project


def rally(eye=(13, 16, 7)):
    truth = synthetic_rally()
    matrix = camera(eye).P
    view = dict(
        ball=project(matrix, truth).tolist(),
        matrices=[matrix.tolist()] * len(truth),
    )
    return truth, view


def test_short_terminal_flight_does_not_inherit_the_previous_arcs_depth():
    truth, view = rally()
    result, _, _ = fit_view(view, FPS)
    # The long set has enough observed curvature to constrain the range.
    arc = slice(round(4.0 * FPS), round(5.4 * FPS))
    estimated = np.array([p[:3] for p in result[arc]])
    assert np.max(np.linalg.norm(estimated - truth[arc], axis=1)) < 1
    # The final 0.4 s projected within 3 px even with almost 5 m of range error.
    assert result[-1] is None
    assert view["ball"][-1] is not None


def test_endline_view_abstains_when_the_fits_put_the_contact_on_opposite_sides():
    truth, view = rally((19, 0, 5))
    result, _, _ = fit_view(view, FPS)
    assert truth[133, 0] > 1
    assert result[133] is None
    assert any(result[96:120])


def test_monocular_estimates_require_a_detection_and_calibration():
    _, view = rally()
    view["matrices"][35:39] = [None] * 4
    view["ball"][105] = None
    result, _, _ = fit_view(view, FPS)
    assert result[35:39] == [None] * 4
    assert result[104] and result[105] is None and result[106]


def test_unusable_calibrations_count_as_cuts_without_losing_other_flights():
    _, view = rally()
    view["matrices"][0] = view["matrices"][35] = None
    expected = fit_view(view, FPS)
    assert expected[0][104]
    singular = np.array(view["matrices"][1])
    singular[1] = 0
    view["matrices"][0] = singular.tolist()
    invalid = np.array(view["matrices"][36])
    invalid[1, 2] = np.nan
    view["matrices"][35] = invalid.tolist()
    assert fit_view(view, FPS) == expected


def test_an_isolated_arc_keeps_the_same_depth_without_neighbouring_hits():
    truth, view = rally()
    full, _, _ = fit_view(view, FPS)
    # Between the dig at 3.78 s and the set at 5.55 s.
    clip = {key: values[91:134] for key, values in view.items()}
    arc, _, _ = fit_view(clip, FPS)
    assert arc[1:-1] == full[92:133]
    estimates = np.array([point[:3] for point in arc[1:-1]])
    assert np.max(np.linalg.norm(estimates - truth[92:133], axis=1)) < 0.5


def high_toss():
    # A panning camera looking horizontally from (0, -15, 3).
    base = np.array([[1200, 640, 0, 9600], [0, 360, -1200, 9000], [0, 1, 0, 15]])
    frames = np.arange(39)
    u = (frames / frames[-1])[:, None]
    xyz = [-3, -4, 4.35] + (u + 0.08 * u * (1 - u)) * [3.5, 0.7, -0.8]
    xyz[:, 2] += 4.905 * frames * (frames[-1] - frames) / FPS**2
    motion = np.array([[[1, 0, k * 0.5], [0, 1, k * 0.3], [0, 0, 1]] for k in frames])
    matrices = motion @ base
    pixels = np.array([project(m, p)[0] for m, p in zip(matrices, xyz, strict=True)])
    noisy = pixels + np.random.default_rng(37).normal(0, 2, pixels.shape)
    ball = [noisy[i].tolist() if pixels[i, 1] >= 0 else None for i in frames]
    return xyz, dict(ball=ball, matrices=matrices.tolist())


def test_high_toss_uses_both_fragments_without_inventing_an_apex():
    truth, view = high_toss()
    result, _, _ = fit_view(view, FPS)
    assert view["ball"][10:26] == result[10:26] == [None] * 16
    assert sum(map(bool, result)) == 23
    for point, expected in zip(result, truth, strict=True):
        if point:
            assert point[3] == "model"
            assert np.linalg.norm(point[:3] - expected) < 0.5


def test_high_toss_requires_continuous_calibration_and_an_offscreen_gap():
    _, view = high_toss()
    assert not any(fit_view(dict(view, weak=True), FPS)[0])
    original = np.array(view["matrices"][18])
    view["matrices"][18] = None
    assert not any(fit_view(view, FPS)[0])
    singular = original.copy()
    singular[0] = 0
    view["matrices"][18] = singular.tolist()
    assert not any(fit_view(view, FPS)[0])
    # A camera following the ball would have seen the apex in this frame.
    pan = np.array([[1, 0, 0], [0, 1, 300], [0, 0, 1]])
    view["matrices"][18] = (pan @ original).tolist()
    assert not any(fit_view(view, FPS)[0])


def test_one_short_fragment_cannot_anchor_an_unobserved_toss():
    _, view = high_toss()
    view["ball"][:5] = [None] * 5
    assert not any(fit_view(view, FPS)[0])


def test_interior_fits_must_agree_with_each_other(monkeypatch):
    arc, view = high_toss()
    matrix = np.asarray(view["matrices"][0])
    observed = np.ones(len(arc), dtype=bool)

    def displaced_fit(base, pixels, mask, fps, trim):
        # Both depth estimates agree with the central fit to within one metre,
        # but their difference grows to 1.5 m at the end of the observation.
        delta = np.linspace(0, 0.75, len(arc))[:, None]
        return arc + delta * [0, -1 if trim == 1 else 1, 0]

    monkeypatch.setattr(flight, "_interior_arc", displaced_fit)
    keep = flight._consistent_range(matrix, arc, project(matrix, arc), observed, FPS)
    assert keep[0] and not keep[-1]
