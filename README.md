# EventHorizon Crypto

> **Short-horizon cryptocurrency prediction research with honest validation and economic evaluation.**

EventHorizon Crypto is a quantitative research project developed under **EventHorizon-AI**, the applied research division of EventHorizon.

The project investigated whether short-horizon BTC/USDT price movements contain predictable directional signals and whether such signals could retain economic value under simulated execution constraints.

The research explored machine learning architectures, temporal validation, statistical uncertainty and simulated maker execution.

**Project status: Research completed for the current iteration. Development is currently on hold.**

---

## Research Overview

The project focused primarily on H0, defined as directional prediction over the next five seconds.

The research examined:

- Multi-horizon and H0-focused predictive models.
- Temporal validation with embargo.
- Walk-forward analysis and temporal stability.
- Block bootstrap and paired gap bootstrap.
- Permutation testing.
- Simulated maker execution and fee sensitivity.
- The distinction between predictive accuracy and economic viability.

The central research question was not simply whether a model could achieve high validation accuracy, but whether its predictive performance could translate into an economically viable strategy.

---

## Research Results

Two principal model configurations were investigated.

| Model | Scope | Validation result | Interpretation |
|---|---|---:|---|
| **Multi-horizon model** | H0–H9 | 51.2% mean honest-validation accuracy; H0 59.9% | Research result |
| **H0-focused model** | H0 only | 60.7% H0 validation accuracy | Validation result, not final proof |

### Important distinction

The 60.7% H0 accuracy came from a validation set used for checkpoint selection and early stopping.

It must not be interpreted as final out-of-sample performance or evidence of a tradable edge.

A validation set supports model selection. An independent, untouched test set is required for a final unbiased evaluation after the model and checkpoint have been fixed.

The research did not establish a final independent out-of-sample predictive edge.

---

## Economic-Viability Study

The economic evaluation investigated whether the predictive signal could produce positive results under a simulated maker-order execution model.

The study used the following checkpoint:

```text
mente_h0_v2_h0_20260717_161041.pt
```

This checkpoint was evaluated using a simulated execution procedure rather than assuming immediate execution at the current market price.

### Simulation assumptions

| Parameter | Assumption |
|---|---|
| Execution type | Maker limit orders |
| Buy order | One tick below current price |
| Sell order | One tick above current price |
| Order waiting window | Five seconds |
| Trade closure | Five seconds after the signal |
| Fill condition | Relevant price high or low touches the limit |
| Fee analysis | Maker-fee sensitivity analysis |

The economic simulation used a different checkpoint from the best H0 validation result. Consequently, the predictive validation result and the economic evaluation must not be treated as measurements of the same model configuration.

### Result

<badge color="danger">Economically unviable</badge>

Under the evaluated execution assumptions, the strategy was economically unviable.

The research therefore did not establish that the observed validation accuracy could be converted into a profitable trading strategy.

---

## Validation Methodology

The research pipeline included several complementary evaluation procedures.

### Temporal validation

- Chronological separation between training and evaluation.
- Embargo between training and evaluation periods.
- Walk-forward analysis.
- Temporal-stability analysis across partitions.

### Statistical uncertainty

- Moving block bootstrap for uncertainty estimation.
- Paired gap bootstrap comparing model and baseline.
- Evaluation procedures designed to preserve relevant temporal dependence.

### Permutation testing

Permutation tests were used to investigate whether observed predictive performance could be distinguished from results obtained under shuffled targets and aligned evaluation masks.

These procedures were part of the research methodology, not proof of a generalizable trading edge.

---

## Research Limitations

The findings must be interpreted within their experimental context.

- The 60.7% H0 result came from a validation set used for checkpoint selection.
- No final independent out-of-sample edge was established.
- The economic simulation used a different checkpoint from the best H0 validation result.
- A limit order was considered filled when the relevant price touched its level. Queue position, partial fills and adverse selection were not modeled.
- Signals could overlap. Position limits, order cancellation and comprehensive risk management were not modeled.
- The displayed execution test used a zero maker fee; fee sensitivity was evaluated separately.
- Results are specific to BTC/USDT data and the evaluated period.
- Simulated execution does not establish real-world execution quality.

### Historical false positives and validation improvements

Initial research iterations produced inflated accuracy estimates due to issues involving autocorrelation and temporal leakage.

These findings motivated stricter temporal validation procedures and additional auditing of the research pipeline.

This history is important: identifying and correcting misleading results is part of the research outcome, not something to omit from the final record.

---

## What Was Learned

The project produced several important methodological lessons:

- Short-horizon financial data can contain strong autocorrelation that makes naive validation misleading.
- Temporal leakage can produce artificially optimistic predictive results.
- Validation accuracy does not establish independent out-of-sample performance.
- Predictive performance does not automatically translate into economic value.
- Execution assumptions, fees and market microstructure can fundamentally change a strategy's results.
- Negative results and documented limitations are essential parts of rigorous quantitative research.

---

## Technical Overview

| Component | Description |
|---|---|
| Predictive architecture | Custom Transformer, BiLSTM and cross-attention |
| Prediction horizons | 10 horizons, from 5 seconds to 1 day |
| Feature engineering | 14 features, including returns, technical indicators, volume and order-flow proxies |
| Training | AdamW with balanced loss across horizons |
| Validation | Temporal validation, walk-forward analysis and embargo |
| Uncertainty | Block bootstrap and paired gap bootstrap |
| Statistical testing | Permutation testing |
| Economic evaluation | Simulated maker execution, PnL and fee sensitivity |

---

## Validation Infrastructure

The research used a dedicated validation methodology that was subsequently extracted into a standalone library:

**[Honest Validation Toolkit](https://github.com/EventHorizon-ia/honest-validation-toolkit)**

The toolkit supports reusable validation and statistical evaluation procedures across research projects.

---

## Project Status

EventHorizon Crypto is currently **on hold**.

The current research iteration is frozen. No active trading deployment, commercially viable strategy or independently confirmed predictive edge is claimed.

The repository is maintained as a historical technical research record, documenting both the experiments and the limitations discovered during development.

---

## EventHorizon

EventHorizon is an independent technology organization with two complementary areas:

- **EventHorizon-Web** — software engineering, websites, web applications and digital systems.
- **EventHorizon-AI** — applied research in machine learning, forecasting and quantitative methods.

Crypto is part of the EventHorizon-AI research portfolio.

---

## Links

| Resource | Repository |
|---|---|
| EventHorizon Hub | [EventHorizon](https://github.com/EventHorizon-ia/EventHorizon) |
| Demand Research | [eventhorizon-demand](https://github.com/EventHorizon-ia/eventhorizon-demand) |
| Crypto Research | [eventhorizon-crypto](https://github.com/EventHorizon-ia/eventhorizon-crypto) |
| Validation Infrastructure | [honest-validation-toolkit](https://github.com/EventHorizon-ia/honest-validation-toolkit) |

---

*EventHorizon — Engineering what comes next.*
