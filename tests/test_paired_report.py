from benchmarks.pairs import paired_results, player_table


def example(**kw):
    row = dict(
        clip="paris",
        mode="flou",
        level=1,
        fps=24,
        tiles=0,
        samples=96,
        players_reference=20,
        players_within_1m=10,
        duration_s=5,
    )
    row.update(kw)
    return row


def test_pairs_require_matching_clip_transform_rate_and_reference():
    cases = [
        example(),
        example(tiles=1, clip="chaumont"),
        example(tiles=1, fps=12),
        example(tiles=1, level=2),
        example(tiles=1, mode="cache"),
    ]
    assert not paired_results(cases)
    assert not paired_results([example(), example(tiles=1, samples=95)])
    assert not paired_results([example(), example(tiles=1, players_reference=15)])
    assert not player_table(cases)


def test_comparison_counts_gains_losses_ties_and_relative_time():
    rows = [example(level=k) for k in range(3)]
    rows.extend(
        example(level=k, tiles=1, players_within_1m=11 - k, duration_s=8 + k)
        for k in range(3)
    )
    assert "| Ensemble | 3 | 50,0 % | 50,0 % | 1 | 1 | 1 | × 1,80 |" in player_table(
        rows
    )
