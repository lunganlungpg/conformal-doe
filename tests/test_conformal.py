import numpy as np
import pytest

import conformaldoe as C


@pytest.fixture
def rng():
    return np.random.default_rng(1)


def test_quantile_rank_and_too_few_scores():
    s = np.arange(1.0, 10)  # 9 scores
    assert C.conformal_quantile(s, 0.1) == 9
    assert C.conformal_quantile(s, 0.5) == 5
    assert C.conformal_quantile(s[:8], 0.1) == float("inf")
    assert C.smallest_sample(0.1) == 9
    assert C.smallest_sample(0.05) == 19


def test_equal_weights_change_nothing(rng):
    s = rng.normal(size=30)
    for a in (0.05, 0.1, 0.33):
        assert C.conformal_quantile(s, a, np.ones(30)) == C.conformal_quantile(s, a)


def brute(D, alpha, y):
    z = np.append(D, y)
    s = np.abs(z - z.mean())
    return np.mean(s >= s[-1] - 1e-12) > alpha


@pytest.mark.parametrize("n,alpha", [(9, 0.1), (12, 0.1), (20, 0.05), (15, 0.3)])
def test_new_block_solves_the_full_conformal_problem(n, alpha, rng):
    D = rng.standard_t(3, n)
    i = C.new_block(D, alpha)
    e = 1e-6
    assert brute(D, alpha, i.low + e) and brute(D, alpha, i.high - e)
    assert not brute(D, alpha, i.low - e) and not brute(D, alpha, i.high + e)
    grid = np.linspace(D.min() - 20, D.max() + 20, 4001)
    accepted = [g for g in grid if brute(D, alpha, g)]
    assert min(accepted) >= i.low - e and max(accepted) <= i.high + e


@pytest.mark.parametrize("law", ["normal", "skewed", "heavy"])
def test_new_block_coverage(law, rng):
    draw = {
        "normal": lambda: rng.normal(size=11),
        "skewed": lambda: rng.lognormal(0, 1, 11),
        "heavy": lambda: rng.standard_cauchy(11),
    }[law]
    hit = 0
    for _ in range(2000):
        x = draw()
        hit += x[-1] in C.new_block(x[:-1], 0.2)
    assert hit / 2000 > 0.8 - 0.03


def test_new_block_needs_enough_blocks():
    i = C.new_block(np.arange(8.0), 0.1)
    assert (i.low, i.high) == (-np.inf, np.inf)


def test_shift_and_scale(rng):
    D = rng.normal(size=15)
    a, b = C.new_block(D), C.new_block(3 * D + 5)
    assert (b.low, b.high) == pytest.approx((3 * a.low + 5, 3 * a.high + 5))


def test_effect_interval_inverts_the_sign_flip_test(rng):
    D = rng.normal(1, 1, 8)
    i = C.effect_interval(D, 0.05)
    assert i.level == pytest.approx(1 - 2 * 6 / 256)
    e = 1e-6
    for tau, inside in ((i.low + e, 1), (i.high - e, 1), (i.low - e, 0), (i.high + e, 0)):
        assert (C.sign_flip_test(D, tau) > 1 - i.level + 1e-9) == bool(inside)


def test_effect_interval_is_exact_for_a_symmetric_law(rng):
    hits = [1.0 in C.effect_interval(1 + rng.standard_cauchy(6), 0.1) for _ in range(3000)]
    level = 1 - 2 * 3 / 64
    assert np.mean(hits) == pytest.approx(level, abs=0.02)


def test_effect_interval_with_random_subsets(rng):
    D = rng.normal(0, 1, 14)
    a = C.effect_interval(D, 0.05)
    b = C.effect_interval(D, 0.05, exact_up_to=5, draws=20000, rng=rng)
    assert (a.low, a.high) == pytest.approx((b.low, b.high), abs=0.05)
    assert C.smallest_blocks(0.05) == 6
    assert C.effect_interval(D[:5], 0.05).width == float("inf")


def test_split_plot_contrast(rng):
    Y = rng.normal(size=(12, 2, 3))
    w = np.outer([0.5, 0.5], [1, -1, 0])
    D = C.block_contrast(Y, w)
    assert np.allclose(D, Y[:, :, 0].mean(1) - Y[:, :, 1].mean(1))
    with pytest.raises(ValueError):
        C.block_contrast(Y, [1, -1])


def test_new_plot_covers_and_pooling_does_not(rng):
    good = bad = 0
    for _ in range(600):
        site = rng.normal(0, 3, 21)
        Y = site[:, None] + rng.normal(size=(21, 6))
        good += Y[-1, 0] in C.new_plot(list(Y[:-1]), 0.2)
        few = site[:5, None] + rng.normal(size=(5, 6))
        bad += rng.normal(0, 3) + rng.normal() in C.pooled_plots(list(few), 0.2)
    assert good / 600 > 0.76
    assert bad / 600 < 0.72


def test_spatial_interval(rng):
    xy = np.argwhere(np.ones((8, 10)))
    y = np.sin(xy[:, 0]) + rng.normal(size=80)
    hits = [y[i] in C.spatial_interval(np.delete(xy, i, 0), np.delete(y, i), xy[i], 0.2, 4.0, rng)
            for i in range(80)]  # fmt: skip
    assert np.mean(hits) > 0.65


def test_a_missing_block_is_left_out(rng):
    D = rng.normal(0.4, 1, 9)
    gap = np.insert(D, 4, np.nan)
    assert C.sign_flip_test(gap) == C.sign_flip_test(D) > 0
    assert C.effect_interval(gap) == C.effect_interval(D)
    assert C.sign_flip_test([np.nan]) == 1


def test_missing_plots_in_blocks_and_fields(rng):
    groups = [rng.normal(size=4) for _ in range(25)]
    gaps = [np.append(g, np.nan) for g in groups] + [np.array([np.nan, np.nan])]
    assert C.new_plot(gaps) == C.new_plot(groups)
    xy, y = np.argwhere(np.ones((7, 7))), rng.normal(size=49)
    y[[3, 20]] = np.nan
    assert np.isfinite(C.spatial_interval(xy, y, [7, 7], rng=rng).width)
    with pytest.raises(ValueError, match="missing"):
        C.conformal_quantile([1, np.nan, 2], 0.5)


def test_many_blocks_use_random_sign_changes():
    rng = np.random.default_rng(3)
    D = rng.normal(size=18)
    p = C.sign_flip_test(D)
    assert C.sign_flip_test(D, exact_up_to=5, rng=rng) == pytest.approx(p, abs=0.02)
    assert C.sign_flip_test(rng.normal(3, 1, 60), rng=rng) == pytest.approx(1e-4)


@pytest.mark.parametrize("alpha", [0, 1, 5, 95])
def test_alpha_is_a_probability(alpha):
    for f in (C.new_block, C.effect_interval):
        with pytest.raises(ValueError, match="alpha"):
            f(np.arange(30.0), alpha)
