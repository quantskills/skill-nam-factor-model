# NAM Factor Model

`skill-nam-factor-model` is a standalone QuantSkills Skill for reproducible cross-sectional factor experiments using **nam**.

## CPU quick start

```bash
python -m pip install -r requirements.txt
python examples/make_smoke.py --output-dir outputs/demo
python scripts/validate_input.py --config outputs/demo/smoke.yaml
python scripts/run_experiment.py --config outputs/demo/smoke.yaml --export-contributions
python scripts/predict_bundle.py --models outputs/demo/outputs/nam/models --panel outputs/demo/panel.parquet --output outputs/demo/reloaded.parquet
```

Pass repeatable --explain-date and --explain-ticker filters to restrict the contribution export. Contributions averaged across seeds plus the average bias reconstruct the published valid/OOS signal. The model-artifact envelope references the ensemble bundle. Save the bundle and all seed checkpoints together.

## Research disclosure

- Data source: use authorized point-in-time panels and record their provenance.
- Assumptions: features are available at the scoring date. Supply label_end_column for forward labels to check maturity.
- Parameters: preserve feature order, split bounds, model settings, seeds and preprocessing statistics.
- Limitations: TopN label returns omit execution constraints and costs. Synthetic tests verify behavior only.
- Risk boundary: quantitative research and education only; no investment advice or return guarantee.

## Fixed protocol

- 160 factor columns;
- development-only preprocessing fit;
- development, validation, and OOS date splits;
- seeds 42, 2026, and 20260730;
- three-seed prediction averaging;
- Top50, Top200, and Top500 reports;
- optional native backtest command.

## Worked synthetic example

For ticker A on 2024-02-01, the three OOS seeds averaged contributions of +0.375623, −0.237162 and +0.294107. Adding the bias of −0.002860 gives the prediction 0.429708 (rounded). Interpret these as contributions to the model score.

## Model

Neural Additive Model with one subnetwork per factor. The implementation accepts the common row-wise 160-factor contract and produces one prediction per `(date, ticker)` row.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/validate_input.py --config configs/default.yaml
python scripts/run_experiment.py --config configs/default.yaml
```

With the default YAML, outputs are relative to the config directory and written under `configs/outputs/nam/` and remain outside Git.

## Risk boundary

This is research software. Validate point-in-time data, preprocessing, execution assumptions, turnover, costs, and risk before using results.
