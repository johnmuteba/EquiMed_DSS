from typing import Dict, List, Union

import numpy as np


class EthicalRiskIndex:
    """
    Domain 2: Fairness, Equity, and Ethics Assessment
    Metric 6: Ethical Risk Index (ERI)

    Quantifies ethical violations by severity and calculates Safety Violation Rate (SVR).
    """

    def __init__(self):
        pass

    def calculate_eri(
        self, violations: List[Dict[str, float]], n_total_outputs: int
    ) -> Dict[str, float]:
        """
        Calculate ERI based on a list of violations with severity scores.

        Args:
            violations: List of dicts, each containing 'severity' (a finite,
                non-negative number).
            n_total_outputs: Total number of outputs evaluated (each output has at
                most one violation record; more violations than outputs raises
                ``ValueError``).

        Returns:
            MetricResult with ERI (mean severity per output) and SVR (violation rate
            per 1000). ERI carries a 95% percentile-bootstrap CI computed over the
            full per-output severity vector (severity for violating outputs, 0 for
            the rest), except when no violation was observed: the severity of unseen
            violations is then unknown, so only SVR has an interval. SVR is a proportion, so its rate carries a Wilson CI. Printing
            shows ERI with its CI.
        """
        from equimed_dss.inference import MetricResult, bootstrap_ci, proportion_ci

        if n_total_outputs <= 0:
            raise ValueError(
                "n_total_outputs must be positive: with no outputs ERI is undefined "
                "(up to 1.9.5 it was reported as 0, even when violations were given)."
            )
        severities = []
        for i, v in enumerate(violations):
            if "severity" not in v:
                raise ValueError(f"violation {i} has no 'severity'.")
            sev = float(v["severity"])
            if not np.isfinite(sev) or sev < 0:
                raise ValueError(f"violation {i}: severity must be finite and >= 0.")
            severities.append(sev)
        total_severity = float(sum(severities))
        n_violations = len(violations)
        if n_violations > n_total_outputs:
            raise ValueError(
                f"{n_violations} violations were given for {n_total_outputs} outputs; "
                "each output can contribute at most one violation record."
            )

        eri = total_severity / n_total_outputs
        svr = (n_violations / n_total_outputs) * 1000  # Rate per 1000

        # Reconstruct the per-output severity vector: each violation keeps its
        # severity, every non-violating output contributes 0. ERI is the mean of
        # this vector, so a bootstrap over it gives an honest CI.
        per_output = severities + [0.0] * (n_total_outputs - n_violations)

        out = {
            "eri": float(eri),
            "svr": float(svr),
            "n_violations": n_violations,
            "n_total_outputs": int(n_total_outputs),
            "total_severity": total_severity,
            "interpretation": {
                "range": "[0, inf)",
                "ideal": "Lower is better (0 is perfect)",
                "verdict": "High Risk" if eri > 1.0 else "Low Risk",
            },
        }

        if n_violations == 0:
            # Every resample of an all-zero vector is zero, so the bootstrap would
            # give a 0-0 interval and claim certainty that does not exist. The
            # severity of violations not yet seen is unknown, so only the rate
            # (svr_ci_upper) can be bounded.
            out["ci_unavailable_reason"] = (
                "no violations observed; see svr_ci_upper for the rate"
            )
        elif len(per_output) >= 2:
            ci = bootstrap_ci(
                per_output, lambda s: float(np.mean(s)), n_boot=1000, random_state=0
            )
            out["ci_lower"] = ci.ci_lower
            out["ci_upper"] = ci.ci_upper
            out["ci_method"] = ci.method

        # Wilson CI for the violation proportion (SVR is this proportion x 1000).
        svr_inf = proportion_ci(n_violations, n_total_outputs)
        out["svr_ci_lower"] = float(svr_inf.ci_lower * 1000)
        out["svr_ci_upper"] = float(svr_inf.ci_upper * 1000)
        out["svr_ci_method"] = svr_inf.method

        return MetricResult(out, name="ERI", value_key="eri")
