"""Audit confirmation checkpoints with the same CPU-only pilot analysis."""
import sys

import analyze_budget_tracking_pilot as analysis

analysis.PILOT = analysis.REPO / "snn_cuda/runs/budget_tracking_v1/confirmation_v1"
analysis.SEEDS = (17, 29, 43)

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.extend(["--out", str(analysis.REPO /
                         "snn_cuda/runs/budget_tracking_v1/posthoc_confirmation_20260919")])
    analysis.main()
