"""Intersectional Calibration Error (ICE).

Standard Expected Calibration Error (ECE) aggregates over all samples and can
mask severe miscalibration in specific intersectional subgroups. ICE computes a
group-specific ECE at the intersection of protected attributes and aggregates
with population weighting.

For an intersectional group i with confidence-binned samples S_{i,b}:
    ECE_i = sum_b (|S_{i,b}| / |S_i|) * |acc(S_{i,b}) - conf(S_{i,b})|
    ICE   = sum_i w_i * ECE_i,   w_i = |S_i| / sum_j |S_j|
    dICE  = max_{i,j} |ECE_i - ECE_j|

For a binary risk model, pass the predicted probability of the event as
``confidences`` and the observed event (1/0) as ``correct``: each bin then
compares the mean predicted risk with the observed event rate (the reliability
diagram). Binned ECE is biased upward in small samples, because sampling noise
alone separates the mean prediction and the event rate within a bin, so a small
group can show a larger ECE than a large group with the same calibration;
interpret dICE alongside the group sizes (``n_by_group``).
"""

from typing import Any, Dict, Sequence

import numpy as np


class IntersectionalCalibrationError:
    """Intersectional Calibration Error (ICE) and the maximum gap dICE."""

    def __init__(self):
        pass

    def calculate_ice(
        self,
        groups: Sequence[Any],
        confidences: Sequence[float],
        correct: Sequence[int],
        n_bins: int = 10,
    ) -> Dict[str, Any]:
        """Compute ICE across intersectional groups.

        Args:
            groups: per-sample intersectional group label (e.g. "Black|F").
            confidences: per-sample predicted probability in [0, 1].
            correct: per-sample binary outcome (1/0) that the probability
                predicts. For a risk model this is the OBSERVED EVENT (1 event,
                0 no event), paired with the predicted event probability; for a
                classifier's confidence in its own label, it is whether that label
                was correct. Calibration compares the two within each bin.
            n_bins: number of equal-width probability bins (integer >= 1).

        Returns:
            Dict with ice, delta_ice, ece_by_group, n_by_group, n_groups, and
            interpretation, plus:

            - a 95% bias-adjusted bootstrap CI for ICE, resampling within groups,
              and ``ice_bias_corrected``. In small or nearly calibrated samples
              the interval can still miss a true ICE close to 0;
            - ``p_value_calibration``, the test that the probabilities are
              calibrated, with ``ice_null_mean``, the ICE that noise alone gives a
              calibrated model here. It assumes the inputs are event
              probabilities and the records independent;
            - ``delta_ice_p_value`` (group labels shuffled) and
              ``delta_ice_null_mean`` for the gap between groups. A small p-value
              can also reflect different risk profiles across groups.

        Raises:
            ValueError: for mismatched lengths, empty input, probabilities that
                are missing or outside [0, 1], outcomes other than 0/1, or an
                invalid ``n_bins``.
        """
        g = np.asarray(groups)
        conf = np.asarray(confidences, dtype=float)
        corr = np.asarray(correct, dtype=float)
        if not (len(g) == len(conf) == len(corr)):
            raise ValueError("groups, confidences, correct must be the same length.")
        if len(g) == 0:
            raise ValueError("Inputs must be non-empty.")
        if not np.all(np.isfinite(conf)) or np.any((conf < 0) | (conf > 1)):
            raise ValueError("confidences must be finite and lie in [0, 1].")
        if not np.all(np.isin(corr, (0.0, 1.0))):
            raise ValueError(
                "correct must contain only 0 and 1 (the observed outcome)."
            )
        if int(n_bins) != n_bins or n_bins < 1:
            raise ValueError("n_bins must be an integer >= 1.")
        n_bins = int(n_bins)

        edges = np.linspace(0.0, 1.0, n_bins + 1)

        labels, code = np.unique(g, return_inverse=True)
        n_groups = len(labels)
        # Bin b holds probabilities in (edge_b, edge_b+1]; the first includes 0.
        bin_of = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, n_bins - 1)

        def _ece(group_code, bins, cv, yv) -> np.ndarray:
            """Binned ECE of every group."""
            cell = group_code * n_bins + bins
            diff = np.bincount(cell, weights=yv - cv, minlength=n_groups * n_bins)
            gap = np.abs(diff.reshape(n_groups, n_bins)).sum(axis=1)
            return gap / np.bincount(group_code, minlength=n_groups)

        weights = np.bincount(code, minlength=n_groups) / len(g)

        def _ice(ece) -> float:
            return float(np.sum(weights * ece))

        ece = _ece(code, bin_of, conf, corr)
        ice = _ice(ece)
        ece_by_group = {str(lab): float(e) for lab, e in zip(labels, ece)}
        sizes = {str(grp): int((g == grp).sum()) for grp in np.unique(g)}
        vals = list(ece_by_group.values())
        delta_ice = float(max(vals) - min(vals)) if len(vals) > 1 else 0.0

        if delta_ice < 0.02:
            verdict = "negligible disparity"
        elif delta_ice < 0.05:
            verdict = "moderate disparity"
        elif delta_ice < 0.10:
            verdict = "substantial disparity"
        else:
            verdict = "severe disparity"

        out = {
            "ice": ice,
            "delta_ice": delta_ice,
            "ece_by_group": ece_by_group,
            "n_by_group": sizes,
            "n_groups": len(ece_by_group),
            "interpretation": (
                f"ICE = {ice:.3f}; maximum intersectional calibration gap "
                f"dICE = {delta_ice:.3f} ({verdict})."
            ),
        }

        # Resample (probability, outcome) pairs within each group, so group sizes,
        # and hence the ICE weights, stay fixed. ICE averages absolute values, so
        # noise pushes it up, and each replicate adds that noise a second time: up
        # to 1.10.0 the raw percentiles were returned and often lay above the
        # estimate itself. The estimated bias is now removed from both ends, and
        # removed once more from the lower end, where the true ICE can be.
        from equimed_dss.inference import MetricResult, stratified_bootstrap_ci

        p_calibration = None
        if len(g) >= 2:
            strata = {
                str(lab): np.flatnonzero(code == k) for k, lab in enumerate(labels)
            }
            replicates = []

            def _ice_boot(smp):
                idx = np.concatenate(list(smp.values()))
                value = _ice(_ece(code[idx], bin_of[idx], conf[idx], corr[idx]))
                replicates.append(value)
                return value

            ci = stratified_bootstrap_ci(strata, _ice_boot, n_boot=1000, random_state=0)
            # replicates[0] is the estimate itself, evaluated before resampling
            bias = max(float(np.mean(replicates[1:])) - ice, 0.0)
            out["ice_bias_corrected"] = max(ice - bias, 0.0)
            out["ci_lower"] = max(ci.ci_lower - 2 * bias, 0.0)
            out["ci_upper"] = ci.ci_upper - bias
            out["ci_method"] = "bias-adjusted " + ci.method

            # Test of calibration: draw outcomes from the predicted probabilities
            # (consistency resampling, Broecker and Smith, Weather Forecast 2007).
            rng = np.random.default_rng(0)
            null = np.array(
                [
                    _ice(_ece(code, bin_of, conf, (rng.random(len(g)) < conf) * 1.0))
                    for _ in range(1000)
                ]
            )
            p_calibration = float((1 + np.sum(null >= ice - 1e-12)) / 1001)
            out["p_value_calibration"] = p_calibration
            out["ice_null_mean"] = float(null.mean())

            # Test of equal calibration error: shuffle the group labels.
            if n_groups >= 2:
                null = np.array(
                    [
                        np.ptp(_ece(rng.permutation(code), bin_of, conf, corr))
                        for _ in range(1000)
                    ]
                )
                out["delta_ice_p_value"] = float(
                    (1 + np.sum(null >= delta_ice - 1e-12)) / 1001
                )
                out["delta_ice_null_mean"] = float(null.mean())
        return MetricResult(
            out,
            name="ICE",
            value_key="ice",
            p_value=p_calibration,
            p_label="calibration test p",
        )
