# Repository structure

## Dependency direction

```text
scripts
  -> pipelines
    -> experiments
      -> data / features / labels / models / evaluation / backtest / reporting
```

Lower layers never import `trading_system.pipelines`.

## Source packages

| Package | Ownership |
|---|---|
| `data` | Parquet loading, chronological splits, context windows, fitted scaling. |
| `features` | Compact technical features and full market feature set. |
| `labels` | Sell/Hold/Buy schema and all label generators. |
| `models` | Registry, common 3D sequence contract, NumPy ANN and optional PyTorch architectures. |
| `training` | Cross-model training policies such as class weights. |
| `evaluation` | Classification metrics and probability threshold calibration. |
| `backtest` | Position decoding, next-bar execution, turnover, fees, benchmarks. |
| `reporting` | Plots and formatted experiment summaries. |
| `visualization` | Read-only artifact catalogue, format adapters, Plotly views and optional Streamlit dashboard. |
| `experiments` | Static/walk-forward runners, leakage-safe search and fair comparison. |
| `pipelines` | CLI arguments and predefined experiment configurations only. |
| `artifacts` | Safe NPZ/JSON states, checksums, manifests and compatibility validation. |

## Model contract

Every model returns probabilities in its declared `classes_` order:

```python
class ProbabilisticSequenceClassifier(Protocol):
    model_name: str
    classes_: np.ndarray

    def fit(self, X_train_3d, y_train, *, X_val=None, y_val=None) -> FitResult: ...
    def predict_proba(self, X) -> np.ndarray: ...
    def state_dict(self) -> dict[str, object]: ...
```

The runner owns canonical `(N, T, F)` windows and realigns columns to fixed
`[Sell, Hold, Buy]` order. The NumPy ANN flattens only inside its sequence
adapter. PyTorch models share one trainer, early stopping, device handling and
deterministic seed policy.

## Reproducible outputs

- Static pipelines can save model state, scaler, ordered features, decision
  policy, metrics, history and immutable run metadata.
- `scripts/training/run_model_comparison.py` writes CSV/JSON reports and reloadable
  per-run artifacts for identical architecture/seed coverage.
- Model search ranks validation only and opens final test once for the frozen
  winner.

## Physical command layout — v2

CLI implementations live in domain subdirectories:

- `scripts/data/{market,context}/`: market acquisition, cleaning and macro vintages.
- `scripts/pfe/{ohlcv,options,context,graph,news}/`: PFE preparation and evidence.
- `scripts/news_sentiment/{fnspid,pilot}/`: FNSPID, FinBERT and RSS.
- `scripts/{labels,trading,gnn,training,visualization}/`: experiments and tools.

The root contains only `README.md`, `layout.json` and `_bootstrap.py`.
The 55 legacy root relays and four obsolete dispatch helpers were removed.
All 55 PFE implementations were physically relocated; their exact v1 source
bytes are archived as non-executable text under `scripts/pfe/_archive/v1/`.
Old root commands are no longer supported. Internal callers, Python imports,
subprocess targets, Bash launchers, documentation and tests use domain paths.
Arguments, datasets, checkpoints and artifact locations are unchanged.

- [Command catalogue](../../scripts/README.md), [test catalogue](../../tests/README.md).
- [Domain relocation map](../../scripts/layout.json).
- [PFE source-lineage contract](pfe/code-relocation.md): immutable original
  recipe identifiers, genuine archived hashes and exact mechanical runtime
  verification. No artifacts or receipts are rewritten to force compatibility.

The command folders are not installed packages named `pfe`, `news_sentiment`
or `data`: those names could mask external dependencies. Qualified imports use
`scripts.*`; CLI bootstraps locate the repository independently of nesting.
PFE multiprocessing executes real modules, without a relay subprocess layer.

## Documentation and test domains

Tests and guides mirror `data/`, `pfe/`, `news_sentiment/`, `labels/`, `trading/`,
`visualization/`, `gnn/` and `training/`. Feature tests/guides use `features/`,
model tests use `models/`, and infrastructure tests use `core/`.
Benchmark and plan folders are separate; `learning/` and `gru-optim/` histories
stay in place. Missing historical tools and optional local outputs are not
fabricated merely to satisfy documentation links.

Pytest includes the repository root, `src/`, `tests/` and `tests/features/` on
its import path. Shared synthetic feature-data factories keep working after
relocation. Tests no longer require removed command aliases.

## Validation — 18 October 2026

All 55 archived PFE sources retain their pre-migration SHA-256 values. Tests
require that every active PFE implementation is exactly the deterministic
relocation of its original, and reject changed archives or business formulas.
Data and non-migrated dependencies retain their actual checksum checks.
Existing stale draft recipes are not silently repaired.

The seven fixed-argument scripts listed in the command manifest are not tested
with `--help`, because that would execute an experiment or local calculation.
Validation results for this physical-layout pass:

- Main environment, full collected suite: **2,507 passed, 35 skipped**.
- Final layout/documentation/label-plot checks, including the subsequently added
  resume/spawn cases: **575 passed, 1 skipped** in the main environment.
- Isolated PFE environment: **545 passed**, including immutable-recipe resume,
  changed-input rejection and canonical-module Windows multiprocessing.
- **83 supported CLI `--help` checks passed**; both Bash launchers passed syntax
  checks. No benchmark, download or training run was launched.
- **155 documentation/index pages**: no broken source/document links. Optional
  local data and artifact outputs are not fabricated or required for the audit.
- **111 existing recipes inspected**, containing 155 migrated-script references:
  all **137 previously matching references still match**; 18 already-divergent
  references remain divergent and are not silently repaired.
- **284 protected source/configuration/input files** remained byte-identical;
  all **55 original PFE sources** are preserved byte-for-byte in their archives.
  The only business-package edit changes a planned CLI subprocess destination
  to its canonical path; no feature/model formula was changed.
- `git diff --check` passed. Temporary migration/smoke-check generators were
  removed; the source-lineage verifier and its deterministic transform remain.

## Data configuration layout

Data configurations are grouped separately under
[`configs/data/active/` and `configs/data/archive/`](../../configs/data/README.md).
Python environment files live in [`requirements/pfe/`](../../requirements/pfe/README.md),
not among active data settings. All 41 original files keep their exact bytes; default
versions are unchanged. Registered logical-path resolution preserves recipe keys
while validating actual file contents. Historical metadata and datasets stay put.

- **10 current configurations, 28 historical configurations, 3 environment files**.
  `current_profile` explicitly retains six graph roles, two preparation roles and
  two news roles. References from historical replay scripts do not imply active
  status; their old default versions are preserved in the archive.
- All **111 existing recipe files** remained byte-identical. Of 94 registered
  configuration references found in them, **92 previously matching references
  still match**; two already-divergent references are not silently repaired.
- Main infrastructure/layout checks: **644 passed, 1 skipped**, including cache
  mutation, earlier-physical-location aliases and immutable-recipe resume cases.
- Isolated PFE/configuration checks: **606 passed**; **37 supported PFE CLI
  `--help` checks passed**. No download, benchmark or feature computation ran.

## Runtime data locations

- `data/processed/`: source parquet datasets.
- `data/derived/`: generated labels and derived tables.
- `artifacts/runs/`: persisted advanced-backtest runs.
- `artifacts/gridsearch/`: search CSV/JSON outputs.
- `artifacts/comparisons/`: multi-model CSV/JSON reports and run artifacts.
- `notebooks/`: research notebooks.
