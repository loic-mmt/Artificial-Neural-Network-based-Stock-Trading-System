# Documentation du package

Je garde ici le fonctionnement du code. Les performances sont dans [benchmarks](../benchmarks/README.md), les prochaines étapes dans [plan](../plan/README.md).

## Architecture

- [Structure du dépôt et sens des dépendances](repo-structure.md).
- [Commandes par domaine](../../scripts/README.md).
- [Tests par domaine](../../tests/README.md).

## Domaines

| Sujet | Documentation |
| --- | --- |
| Marché et macro | [Collecte, nettoyage, snapshots et vintages](data/README.md) |
| PFE | [OHLCV, options, contexte, graphes et news](pfe/README.md) |
| Sentiment | [FNSPID, FinBERT et RSS](news-sentiment/README.md) |
| Features | [Expansion, FracDiff et pondération](features/README.md) |
| Labels | [Diagnostics et benchmark label/loss](labels/README.md) |
| GNN | [Contrats et orchestration multimodale](gnn/README.md) |
| Entraînement | [Losses, CV, surapprentissage, mémoire et diagnostics](training/README.md) |
| Trading | [Exécution, états de portefeuille et shorts](trading/README.md) |
| Visualisation | [Dashboard des résultats](visualization/README.md) |
