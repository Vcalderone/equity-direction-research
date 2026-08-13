# Architecture

## Design philosophy

The system is deliberately a **two-module research platform**, not a package
hierarchy. `stock_predictor.py` contains the complete research pipeline in a
single auditable file — a quant reviewer can read the entire data flow top to
bottom in one sitting, which is worth more than aesthetic modularity in code
whose primary risk is *silent statistical error*, not merge conflicts.
`reporting.py` is strictly read-only presentation: it consumes pipeline
outputs and recomputes display quantities through the pipeline's own pricing
functions, so report and console can never disagree.

```mermaid
flowchart TB
    subgraph research ["stock_predictor.py — research pipeline"]
        direction TB
        DL[Data layer<br/>download + cache + validation]
        FE[Feature engineering]
        WF[Walk-forward validation]
        BT[Backtest + inference]
        HO[Holdout evaluation]
    end
    subgraph present ["reporting.py — presentation (read-only)"]
        RPT[HTML + PDF + figures]
    end
    subgraph persist ["persistence"]
        CACHE[(.data_cache/)]
        RUNS[(runs/*.json)]
        REPORTS[(reports/)]
    end
    DL <--> CACHE
    research --> RUNS
    research --> RPT
    RPT --> REPORTS
    TESTS[test_stock_predictor.py<br/>18 offline tests] -.verifies.-> research
    TESTS -.verifies.-> present
```

## Folder structure

```mermaid
flowchart LR
    ROOT[quant/] --> SP[stock_predictor.py<br/>pipeline ~1400 lines]
    ROOT --> RP[reporting.py<br/>report generation]
    ROOT --> TS[test_stock_predictor.py<br/>test suite]
    ROOT --> CFG[config.example.json]
    ROOT --> DOCS[docs/<br/>7 documents]
    ROOT --> EX[examples/<br/>sample report]
    ROOT --> GEN["generated (gitignored):<br/>.data_cache/ runs/ reports/"]
```

## Data flow

```mermaid
flowchart LR
    Y[Yahoo Finance] -->|"yf.download (12h TTL cache)"| V[validate_price_data<br/>dedupe, positive prices,<br/>extreme-move warnings]
    Y -->|batched macro| M[build_macro_features<br/>coverage-gated,<br/>bounded ffill]
    V --> F[build_features<br/>18 causal features<br/>+ target at t+1]
    M --> F
    F -->|85%| R[research window]
    F -->|last 15%| H[holdout<br/>quarantined]
    R --> WFV[run_walk_forward<br/>TimeSeriesSplit + gap,<br/>min-train floor]
    WFV --> CMP[comparison table<br/>ranked by fold-mean AUC]
    CMP -->|winner| HE[evaluate_holdout<br/>fit once, evaluate once]
    H --> HE
```

## Model workflow (per walk-forward fold)

```mermaid
sequenceDiagram
    participant T as Training window
    participant V as Internal 70/30 split
    participant M as Calibrated model
    participant X as Test block (embargoed)
    T->>V: fit clone on front 70% (minus embargo)
    V->>V: tune threshold on OOS probabilities,<br/>cost-aware Sharpe, lag applied
    T->>M: fit on full training window
    M->>X: predict_proba
    X->>X: store y_true, proba, threshold,<br/>fwd_return, realized_vol
```

## Key architectural decisions

| Decision | Rationale | Trade-off accepted |
|---|---|---|
| Single-file pipeline | Full statistical audit in one read | Less conventional than a package |
| Globals as config, overridden only in `main()` | Zero indirection; config file + CLI layered on top | Not thread-safe (irrelevant here) |
| Reporting is read-only and non-fatal | A plot bug can never invalidate a research run | Report duplicates some computation (cheap) |
| Pickle TTL cache, not a database | Reliability vs rate limits + intra-session reproducibility | No long-term data versioning |
| `unittest` (stdlib), no pytest | Zero test dependencies | Slightly more verbose tests |
| Sentinel (`None`) defaults for cost/direction params | Import-time default freezing broke CLI overrides | Two extra lines per function |

## Configuration precedence

`module defaults` → overridden by `--config file.json` → overridden by
explicit CLI flags. Every run's effective configuration is snapshotted by
`current_config()` into both the JSON manifest and the report, so any result
can be reproduced from its manifest.
