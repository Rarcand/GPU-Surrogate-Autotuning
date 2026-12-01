PYTHON ?= python3
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

EXP = $(PYTHON) -m analysis.surrogate.scripts.experiments
REPORT = $(PYTHON) -m analysis.surrogate.scripts.reporting
OUT = results/comparisons
BRIDGE = $(OUT)/architecture-bridge
SPECS = $(OUT)/architecture-ablation/device-specs.csv
POLICIES = $(OUT)/hardware-feedback/cases.csv.gz

.PHONY: tables reproduce profiles hardware-feedback forecasts matched family-mechanisms portfolio-checks calibration geometry-ridge manuscript-examples submission-artifact
tables:
	$(REPORT).render_shortlist_table $(OUT)
	$(REPORT).manuscript_examples

reproduce: profiles hardware-feedback forecasts matched family-mechanisms portfolio-checks calibration geometry-ridge
	$(MAKE) tables

profiles:
	$(EXP).architecture_ablation . $(OUT)/architecture-ablation
	$(EXP).hardware_belief_replay . $(OUT)/hardware-belief

hardware-feedback:
	$(EXP).hardware_feedback . $(SPECS) $(OUT)/hardware-feedback

forecasts:
	$(EXP).unqueried_preferences . $(OUT)/unqueried-preferences
	$(EXP).unqueried_preferences . $(OUT)/fixed-probe-sensitivity --probe-policy fixed-source-average

matched: hardware-feedback forecasts
	$(REPORT).cross_device_opportunity . $(OUT)/cross-device-opportunity
	$(REPORT).architecture_bridge --root .
	$(REPORT).matched_random_four . $(OUT)
	$(REPORT).matched_portfolio_four . $(BRIDGE)
	$(REPORT).matched_lowest_four . $(BRIDGE)/lowest-four.csv

family-mechanisms: hardware-feedback
	$(EXP).family_mechanisms . $(POLICIES) $(OUT)/family-mechanisms
	$(REPORT).layernorm_choices $(OUT)

portfolio-checks: matched
	$(REPORT).shape_blind_four . $(OUT)
	$(REPORT).exact_gather_four . $(BRIDGE)

calibration: hardware-feedback
	$(EXP).device_response_prior . $(SPECS) $(POLICIES) $(OUT)/device-response-prior
	$(EXP).resource_state_calibration . $(OUT)/resource-state

geometry-ridge: profiles hardware-feedback
	$(REPORT).four_trial_geometry_ridge $(OUT)/hardware-belief

manuscript-examples:
	$(REPORT).manuscript_examples

submission-artifact:
	$(PYTHON) tools/package_submission.py
