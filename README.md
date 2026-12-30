# NAM Factor Model

`skill-nam-factor-model` is a standalone QuantSkills Skill for reproducible cross-sectional factor experiments using **nam**.

## 方法与可复现实验

训练神经加性模型，逐因子解释验证期和样本外的股票预测。 每个因子由一个单变量子网络处理，总分是所有缩放后贡献与偏置之和。贡献对应经过插补和标准化的输入，单位与模型预测一致。验证集使用开发期模型，OOS 使用开发期加验证期重新训练的模型。

```bash
python -m pip install -r requirements.txt
python examples/make_smoke.py --output-dir outputs/demo
python scripts/validate_input.py --config outputs/demo/smoke.yaml
python scripts/run_experiment.py --config outputs/demo/smoke.yaml --export-contributions
python scripts/predict_bundle.py --models outputs/demo/outputs/nam/models --panel outputs/demo/panel.parquet --output outputs/demo/reloaded.parquet
```

数据为 Parquet 长表，主键为 date、ticker。按开发期拟合插补与缩放，在验证和 OOS 上复用。三个时间段必须顺序互斥。前瞻收益应提供 data.label_end_column 供成熟日期核验；没有该列时需在上游对齐。重载使用保存的有序特征、统计量、配置和各随机种子权重。可用 --explain-date YYYYMMDD 和 --explain-ticker 过滤解释范围，每个参数可重复。

标准输出为 model_artifact.json，信号位于 signals/。reports/valid 和 reports/oos 中的 factor_contributions.parquet 按股票、日期和因子给出贡献。prediction_breakdown.parquet 给出偏置和预测总分。

## 研究披露

- 数据来源：合成样例或用户提供且有权使用的时点数据。
- 假设：特征在形成信号时可见，前瞻标签须在各自区间内成熟。
- 参数：记录日期边界、预处理、超参数、种子和特征顺序。
- 限制：TopN 报告是标签统计，实际表现受交易成本、流动性和样本区间影响。
- 风险边界：仅供量化研究与教育使用，不构成投资建议或收益保证。

## 默认实验设置

- 160 factor columns;
- development-only preprocessing fit;
- development, validation, and OOS date splits;
- seeds 42, 2026, and 20260730;
- three-seed prediction averaging;
- Top50, Top200, and Top500 reports;
- optional native backtest command.

## 合成样例中的一条解释

2024-02-01 的合成股票 A，经三个 OOS 模型平均后，factor_a 贡献 +0.375623、factor_b 贡献 −0.237162、factor_c 贡献 +0.294107，偏置为 −0.002860。四项相加得到预测值 0.429708（显示值经四舍五入）。这些贡献解释模型分数，数值因软件环境和训练配置而异。

## 模型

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
