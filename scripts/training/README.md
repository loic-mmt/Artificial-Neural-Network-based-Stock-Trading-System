# Entraînement, comparaisons et diagnostics

- `run_attention_reset_ablation.py`
- `run_denoising_ablation.py`
- `run_stock_mixer_ablation.py`
- `run_loss_comparison.py`
- `run_model_comparison.py`
- `run_walkforward.py`
- `run_gridsearch_walkforward.py`
- `run_multi_ticker.py`
- `run_multi_ticker_long_short.py`
- `run_single_ticker.py`
- `run_single_ticker_features.py`
- `run_single_ticker_long_short.py`
- `run_single_ticker_long_short_features.py`
- `run_post_open_pilot.py`
- `diagnose_learning.py`
- `replay_gru_sharpe_cv.py`
- `compare_benchmark_exposure.py`
- `benchmark_memory.py`
- `screen_pfe_features.py` : cache et première réduction PFE par TRAIN.
- `audit_pfe_proxies.py` : audit CPU des survivantes.
- `compare_pfe_feature_budgets.py` : budgets 256/512/1 024, action + contexte,
  listes par fold et reprise sans recalcul.
- `run_post_open_intraday_benchmark.py` : comparaison post-open daily/H1,
  GRU/GNN/fusion, 108 configurations et reprise par époque.
- `prepare_post_open_support.py` : helper offline du runtime PFE isolé,
  calendrier XNYS et amorçage OHLCV sélectionné ; appelé par le runner.

[Documentation](../../docs/src/training/README.md)

[Filtrage PFE : protocole, commande et sorties](../../docs/plan/pfe/us-feature-screening.md)

[Benchmark post-open daily/H1](../../docs/plan/pfe/us-post-open-intraday-benchmark.md)

Implémentations réelles dans ce dossier. Anciens chemins plats supprimés ;
utiliser ces commandes et les imports qualifiés `scripts.*`.
Paramètres et emplacements des données/sorties inchangés.
