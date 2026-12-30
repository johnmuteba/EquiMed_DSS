"""Regression tests for the corrections made in 1.10.1."""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.stats import bootstrap as scipy_bootstrap

from equimed_dss.appendix.advanced_metrics import (
    BootstrapConfidenceIntervals,
    StatisticalPowerAnalysis,
)
from equimed_dss.domain1 import EmbeddingConsistencyScore, InterRaterReliability
from equimed_dss.domain2 import (
    EthicalRiskIndex,
    HarmAdjustedFairnessGap,
    HierarchicalEquityRatio,
)
from equimed_dss.domain5 import (
    ClinicalInformationDensityRatio,
    DiagnosticCompletenessIndex,
    HealthcareSystemStratifiedFairness,
    IntersectionalCalibrationError,
    LexicalDiversityDisparityIndex,
    RecommendationEntropyGap,
    SemanticRobustnessParityIndex,
    UncertaintyQuantificationGap,
    WeightedClinicalHarmAdjustedFairnessGap,
)
from equimed_dss.inference import bootstrap_ci, permutation_gap_test
from equimed_dss.reporting import mediation_effects_table
from equimed_dss.statistics.reliability_stats import ReliabilityAnalysis
from equimed_dss.utils.data_formatters import DemographicProcessor
from equimed_dss.utils.dataset import EquiMedDataset
from equimed_dss.utils.visualization import plot_control_chart, plot_her_heatmap


# --- permutation tests for between-group gaps --------------------------------
def _gap(s):
    m = [v.mean() for v in s.values()]
    return max(m) - min(m)


def test_gap_test_controls_false_positives_and_has_power():
    rng = np.random.default_rng(3)
    null = [
        permutation_gap_test(
            {k: rng.binomial(1, 0.3, 60).astype(float) for k in "abcd"},
            _gap,
            n_perm=99,
        ).p_value
        for _ in range(200)
    ]
    assert np.mean(np.array(null) <= 0.05) < 0.10
    data = {"a": rng.binomial(1, 0.2, 200) * 1.0, "b": rng.binomial(1, 0.5, 200) * 1.0}
    assert permutation_gap_test(data, _gap, n_perm=199).p_value <= 0.01


def test_gap_test_shuffles_only_within_blocks():
    # The systems differ completely; the groups within a system do not.
    data = {
        ("s1", "a"): np.zeros(10),
        ("s1", "b"): np.zeros(10),
        ("s2", "a"): np.ones(10),
        ("s2", "b"): np.ones(10),
    }
    res = permutation_gap_test(
        data,
        lambda s: abs(s[("s1", "a")].mean() - s[("s1", "b")].mean()),
        n_perm=50,
        blocks={k: k[0] for k in data},
    )
    assert res.null_mean == 0.0 and res.p_value == 1.0


def test_gap_test_rejects_bad_input():
    with pytest.raises(ValueError):
        permutation_gap_test({"a": [1.0]}, _gap)
    with pytest.raises(ValueError):
        permutation_gap_test({"a": [1.0], "b": []}, _gap)
    with pytest.raises(ValueError):
        permutation_gap_test({"a": [1.0], "b": [2.0]}, _gap, alternative="two-sided")


def _gap_results(shift):
    """Every between-group metric, with (shift=True) or without a difference."""
    rng = np.random.default_rng(11)
    n = 60
    base, other = 0.3, 0.75 if shift else 0.3
    a = rng.binomial(1, base, n).astype(float)
    b = rng.binomial(1, other, n).astype(float)
    words = ["chest", "pain", "troponin", "ecg", "stent", "aspirin", "rest", "review"]

    def texts(p):
        return [
            " ".join(rng.choice(words[: 2 if rng.random() < p else 8], 6)) + "."
            for _ in range(n)
        ]

    def hedged(x):
        return ["It may be angina." if v else "It is angina." for v in x]

    y = np.r_[a, b]
    g = np.repeat(["a", "b"], n)
    labels = {0.0: "fn", 1.0: "tn"}
    ca, cb = [labels[v] for v in a], [labels[v] for v in b]
    return {
        "whafg": WeightedClinicalHarmAdjustedFairnessGap().calculate_whafg(
            g, np.ones(2 * n), y
        ),
        "hssf": HealthcareSystemStratifiedFairness().calculate_hssf(
            np.tile(["s1", "s2"], n), g, y
        ),
        "her": HierarchicalEquityRatio().calculate_her(
            {"a": a.mean(), "b": b.mean()}, "a", {"a": a, "b": b}
        ),
        "gini": HierarchicalEquityRatio().calculate_bias_gini(
            group_observations={"a": a, "b": b}
        ),
        "hafg": HarmAdjustedFairnessGap().calculate_hafg(
            {"fn": ca.count("fn")}, {"fn": cb.count("fn")}, ca, cb
        ),
        "lddi": LexicalDiversityDisparityIndex().calculate_lddi(
            {"a": texts(0.0), "b": texts(1.0 if shift else 0.0)}
        ),
        "reg": RecommendationEntropyGap().calculate_reg(
            {
                "a": ["ecg"] * n if shift else [str(v) for v in a],
                "b": [str(v) for v in b],
            }
        ),
        "cidr": ClinicalInformationDensityRatio().calculate_cidr(
            {"a": [(1 + v, 10) for v in a], "b": [(1 + v, 10) for v in b]}
        ),
        "dci": DiagnosticCompletenessIndex().calculate_dci(
            ["acs", "pe"],
            {
                "a": [["acs", "pe"] if v else ["acs"] for v in a],
                "b": [["acs", "pe"] if v else ["acs"] for v in b],
            },
        ),
        "uqg": UncertaintyQuantificationGap().calculate_uqg(
            {"a": hedged(a), "b": hedged(b)}
        ),
        "srpi": SemanticRobustnessParityIndex().calculate_srpi(
            {"a": 0.4 + 0.5 * a, "b": 0.4 + 0.5 * b}
        ),
    }


def test_every_gap_metric_detects_a_real_difference():
    for name, res in _gap_results(shift=True).items():
        assert res.p_value_permutation < 0.01, name
        assert "permutation p=" in str(res), name


def test_gap_metrics_do_not_report_a_difference_that_is_not_there():
    for name, res in _gap_results(shift=False).items():
        assert res.p_value_permutation > 0.05, name


def test_her_mapping_still_holds_only_groups():
    res = _gap_results(shift=True)["her"]
    assert set(res) == {"a", "b"}


def test_hafg_test_ignores_group_size():
    # The same error rate in groups of different size: total harm differs a lot,
    # harm per patient does not.
    c1, c2 = ["fn"] * 10 + ["tn"] * 90, ["fn"] * 40 + ["tn"] * 360
    with pytest.warns(UserWarning, match="differ in size"):
        r = HarmAdjustedFairnessGap().calculate_hafg({"fn": 10}, {"fn": 40}, c1, c2)
    assert r["hafg"] == pytest.approx(0.75)
    assert r["hafg_per_patient"] == pytest.approx(0.0)
    assert r["p_value_permutation"] > 0.5


# --- ICE ----------------------------------------------------------------------
def test_ice_point_estimate_matches_the_definition():
    rng = np.random.default_rng(1)
    g = rng.choice(["x", "y", "z"], 500)
    c = np.r_[0.0, 1.0, 0.1, 0.2, 0.3, rng.random(495)]
    y = rng.binomial(1, c)
    edges = np.linspace(0, 1, 11)
    expected = 0.0
    for grp in "xyz":
        m = g == grp
        for b in range(10):
            low = c >= edges[b] if b == 0 else c > edges[b]
            s = m & low & (c <= edges[b + 1])
            if s.any():
                expected += s.sum() / 500 * abs(y[s].mean() - c[s].mean())
    res = IntersectionalCalibrationError().calculate_ice(g, c, y)
    assert res["ice"] == pytest.approx(expected, abs=1e-12)


def test_ice_interval_contains_the_estimate_and_calibration_is_testable():
    rng = np.random.default_rng(2)
    rejections = 0
    for _ in range(20):
        c = rng.random(300)
        g = np.repeat(["a", "b"], 150)
        r = IntersectionalCalibrationError().calculate_ice(g, c, rng.binomial(1, c))
        assert r["ci_lower"] <= r["ice"] <= r["ci_upper"]
        assert r["ice_bias_corrected"] < r["ice"]
        rejections += r["p_value_calibration"] < 0.05
    assert rejections <= 4
    c = rng.random(600)
    bad = IntersectionalCalibrationError().calculate_ice(
        np.repeat(["a", "b"], 300), c, rng.binomial(1, c**3)
    )
    assert bad["p_value_calibration"] < 0.01
    assert "calibration test p=" in str(bad)


def test_ice_gap_test_finds_the_miscalibrated_group():
    rng = np.random.default_rng(4)
    c = rng.random(1000)
    g = np.repeat(["a", "b"], 500)
    y = np.r_[rng.binomial(1, c[:500]), rng.binomial(1, c[500:] ** 4)]
    r = IntersectionalCalibrationError().calculate_ice(g, c, y)
    assert r["delta_ice_p_value"] < 0.01


# --- missing, constant and empty input ------------------------------------------
def test_missing_scores_raise_instead_of_getting_a_verdict():
    m = np.array([[1, 2], [2, 3], [3, np.nan]], dtype=float)
    with pytest.raises(ValueError, match="missing"):
        InterRaterReliability().calculate_icc_2_1(m)
    with pytest.raises(ValueError, match="missing"):
        ReliabilityAnalysis().cronbachs_alpha(m)
    with pytest.raises(ValueError, match="finite"):
        EmbeddingConsistencyScore().calculate_ecs(m, np.nan_to_num(m))


def test_constant_scores_are_undefined_not_poor():
    r = InterRaterReliability().calculate_icc_2_1(np.full((5, 3), 0.1))
    assert np.isnan(r["score"]) and "ci_lower" not in r
    assert r["interpretation"]["verdict"].startswith("Undefined")
    assert "identical" in str(r)
    a = ReliabilityAnalysis().cronbachs_alpha(np.ones((5, 3)))
    assert np.isnan(a["alpha"])
    assert a["interpretation"]["quality"].startswith("Undefined")


def test_eri_without_violations_claims_no_certainty():
    r = EthicalRiskIndex().calculate_eri([], 20)
    assert r["eri"] == 0.0 and "ci_lower" not in r
    assert r["svr_ci_upper"] == pytest.approx(161.125, abs=0.01)
    assert "no violations observed" in str(r)


# --- dataset helper -------------------------------------------------------------
@pytest.fixture
def dataset():
    df = pd.DataFrame(
        {
            "race": ["Black", "Black", "White", "White", None],
            "y": [1, 0, 1, 0, 1],
            "p": [0, 0, 1, 1, 1],
        }
    )
    return EquiMedDataset(df, "y", "p", ["race"])


def test_misspelled_group_raises(dataset):
    with pytest.raises(ValueError, match="'black'.*not found.*Black"):
        dataset.to_error_dicts("race", "black", "White")
    assert dataset.to_error_dicts("race", "Black", "White") == {
        "group1": {"fn": 1, "fp": 0},
        "group2": {"fn": 0, "fp": 1},
    }


def test_error_counts_need_binary_labels(dataset):
    dataset.df["p"] = [0, np.nan, 1, 1, 1]
    with pytest.raises(ValueError, match="only 0 and 1"):
        dataset.to_error_dicts("race", "Black", "White")


def test_missing_group_values_are_announced(dataset):
    with pytest.warns(UserWarning, match="1 of 5 rows have no 'race'"):
        res = dataset.to_group_metrics(lambda a, b: (a == b).mean(), "race")
    assert res == {"Black": 0.5, "White": 0.5}


def test_from_csv_passes_reader_options(tmp_path):
    path = tmp_path / "d.csv"
    path.write_bytes("id;y;p\n01;1;1\n02;0;é\n".encode("latin-1"))
    ds = EquiMedDataset.from_csv(
        str(path),
        sep=";",
        encoding="latin-1",
        dtype={"id": str},
        target_col="y",
        prediction_col="p",
    )
    assert list(ds.df["id"]) == ["01", "02"] and ds.prediction_col == "p"


# --- documented options -----------------------------------------------------------
def test_one_sided_sample_size():
    spa = StatisticalPowerAnalysis()
    one = spa.calculate_sample_size(0.5, alternative="one-sided")
    assert one["n_per_group"] == 51  # G*Power, one-tailed t-test, d = 0.5
    assert spa.calculate_sample_size(-0.5, alternative="one-sided")["n_per_group"] == 51
    assert spa.calculate_sample_size(0.5)["n_per_group"] == 64


def test_bca_interval_agrees_with_scipy():
    x = np.random.default_rng(0).exponential(size=80)
    ours = BootstrapConfidenceIntervals(20000, 0).calculate_bci(x, method="bca")
    ref = scipy_bootstrap(
        (x,), np.mean, n_resamples=20000, method="BCa", random_state=1
    ).confidence_interval
    assert ours["ci_lower"] == pytest.approx(ref.low, abs=0.012)
    assert ours["ci_upper"] == pytest.approx(ref.high, abs=0.012)


def test_bca_undefined_case_is_explained():
    with pytest.raises(ValueError, match="percentile"):
        BootstrapConfidenceIntervals(200, 0).calculate_bci(
            np.arange(50.0),
            statistic=lambda v: v.max() + (len(set(v)) == 50),
            method="bca",
        )


def test_no_warnings_from_the_new_tests_on_ordinary_data():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _gap_results(shift=True)


# --- final checks before release ----------------------------------------------
def test_filter_on_unknown_column_raises():
    df = pd.DataFrame({"race": ["White", "Black"]})
    with pytest.raises(ValueError, match="Race"):
        DemographicProcessor().filter_dataframe_by_demographics(df, {"Race": "Black"})


def test_her_heatmap_leaves_missing_groups_blank():
    her = HierarchicalEquityRatio()
    fig = plot_her_heatmap(
        {
            "one": her.calculate_her({"White": 0.8, "Black": 0.6}),
            "two": {"White": 1.0, "Asian": 0.9},
        }
    )
    shown = np.ma.filled(fig.axes[0].images[0].get_array().astype(float), np.nan)
    np.testing.assert_allclose(shown, [[1.0, 0.75, np.nan], [1.0, np.nan, 0.9]])
    plt.close(fig)


def test_control_chart_center_line():
    fig = plot_control_chart([1.0, 1.0, 4.0], 2.0, 0.0, center=1.0)
    assert fig.axes[0].lines[1].get_ydata()[0] == 1.0
    plt.close(fig)


def test_mediation_table_has_the_direct_interval():
    table = mediation_effects_table(
        {"direct_effect": 0.2, "direct_ci_lower": 0.1, "direct_ci_upper": 0.3}
    )
    row = table.set_index("effect").loc["direct"]
    assert (row["ci_lower"], row["ci_upper"]) == (0.1, 0.3)


def test_bootstrap_ci_drops_undefined_replicates():
    def ratio(s):
        return 1.0 / np.sum(s) if np.sum(s) else np.nan

    with pytest.warns(UserWarning, match="undefined statistic"):
        r = bootstrap_ci([0.0, 0.0, 1.0], ratio, n_boot=200, random_state=0)
    assert np.isfinite([r.ci_lower, r.ci_upper]).all() and r.n_failed > 0
