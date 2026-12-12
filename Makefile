PY = conda run --no-capture-output -n sde-risk python -u

.PHONY: test backtest impact verify reproduce-fast

test:
	$(PY) -m pytest tests -q

backtest:
	$(PY) scripts/23_backtest_refined.py > results/backtest_refined.log

impact:
	$(PY) scripts/24_impact_sensitivity.py > results/impact_sensitivity.log

verify:
	$(PY) scripts/verify_claims.py

reproduce-fast: test backtest impact verify
