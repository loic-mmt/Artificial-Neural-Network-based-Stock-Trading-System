# Résultats des benchmarks

Le [résumé général](../benchmark-summary.md) sert de point d'entrée. Chaque fiche conserve la question, les résultats, la décision et les limites. Une configuration prête n'est pas un résultat obtenu.

Index par domaine : [labels](labels/README.md), [GNN](gnn/README.md),
[entraînement](training/README.md), [trading et MT5](trading/README.md),
[sentiment](news-sentiment/README.md).

- [Labels M0 à M3](labels/label-methods.md).
- [Qualité des cinq labels US, sans entraînement](labels/label-quality-us.md).
- [Labels, CE, financière et hybride US après l'open, 99 entraînements](labels/us-label-loss-post-open.md).
- [États de trade et de portefeuille S0-S3 en overnight, 72 entraînements](trading/us-trade-state-overnight.md).
- [Spécialisation des shorts US, 81 fits et 486 trajectoires](trading/us-short-decisions.md).
- [Learning improvements, 01 à 23](learning/README.md).
- [Optimisation GRU, 01 à 14](gru-optim/README.md).
- [US GNN et marché](gnn/us-relational-market-benchmark.md), [exposition comparable](gnn/us-exposure-comparison.md), [interaction features/gate](gnn/us-feature-gate-interaction.md).
- MT5 : [France](trading/mt5-france.md), [US](trading/mt5-us.md), [décodages](trading/mt5-decoders.md), [réentraînement](trading/mt5-retraining.md), [allocation](trading/mt5-allocation.md), [live](trading/mt5-live.md).
- Diagnostics : [régime et shorts](training/market-regime-short-filter.md), [tickers US](training/us-ticker-diagnostics.md), [apprentissage GRU32, traces et décisions](training/gru-learning-diagnostics.md).
- Trading : [premier replay](trading/trading-initial-replay.md), [sorties](trading/trading-exit-ablation.md), [validation OU](trading/trading-ou-validation.md).
- Sentiment : [index des études](news-sentiment/README.md), [pilote RSS et FinBERT](news-sentiment/news-sentiment-rss-pilot.md), validation technique uniquement ; [FNSPID, polarité et cinq permutations](news-sentiment/news-sentiment-fnspid.md), comparaison financière exploratoire sur 53 actions.

Les numéros learning et GRU sont indépendants. Je ne classe pas ensemble des résultats aux coûts, périodes ou prix d'exécution différents.
