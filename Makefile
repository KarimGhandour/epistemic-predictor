.PHONY: sync lint test smoke pilot reproduce-cpu clean

UV ?= uv

sync:
	$(UV) sync

lint:
	$(UV) run ruff check src tests experiments

test:
	$(UV) run pytest -v

smoke:
	$(UV) run python -m experiments.e0_oracle_validation.run --smoke
	$(UV) run python -m experiments.e1_contextualization.run_pilot --smoke
	$(UV) run python -m experiments.e2_source_dependence.run_pilot --smoke

reproduce-cpu:
	$(UV) run python -m experiments.e0_oracle_validation.run
	$(UV) run python -m experiments.e1_contextualization.run_pilot
	$(UV) run python -m experiments.e2_source_dependence.run_pilot
	$(UV) run python -m epistemic.visualization.plots

clean:
	rm -rf .pytest_cache .ruff_cache src/*.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} +
