# Surrogate analysis

[hardware_belief_replay.py](experiments/hardware_belief_replay.py) reads the measured grids and holdout assignments, fits the ridge prior, and updates the candidate latency forecasts after each trial. The resource descriptors are in [features/](features/).

[hardware_feedback.py](experiments/hardware_feedback.py) compares fixed and adaptive searches. [unqueried_preferences.py](experiments/unqueried_preferences.py) gives each forecaster the same four observations and scores its next recommendation and the kernel it retains. [matched_portfolio_four.py](reporting/matched_portfolio_four.py) constructs the reusable source portfolios.

The [Makefile](../../../Makefile) runs the analyses in dependency order. The [results guide](../../../results/comparisons/README.md) maps each comparison to the paper.
