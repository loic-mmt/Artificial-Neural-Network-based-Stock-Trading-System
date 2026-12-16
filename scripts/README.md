# Commandes du projet

| Domaine | Entrée |
| --- | --- |
| Données marché et macro | [Collecte et préparation](data/README.md) |
| PFE | [OHLCV, options, contexte, graphes et news](pfe/README.md) |
| Sentiment | [FNSPID, FinBERT et RSS](news_sentiment/README.md) |
| Labels | [Diagnostics et benchmark label/loss](labels/README.md) |
| Trading | [Backtests, OU, états et shorts](trading/README.md) |
| GNN | [Graphes, marché et multimodal](gnn/README.md) |
| Entraînement | [Modèles, losses, walk-forward et diagnostics](training/README.md) |
| Visualisation | [Dashboard local](visualization/README.md) |

Lancer les commandes depuis la racine avec l'environnement correspondant.
Les anciennes commandes plates ont été supprimées : utiliser les chemins des
sous-dossiers. La racine ne contient que cet index, `layout.json` et le bootstrap
commun. Les imports et sous-processus du projet utilisent les nouvelles adresses.
Arguments, environnements et emplacements des données/sorties restent identiques.

PFE : les implémentations sont réellement déplacées. Les sources v1 scellées sont
archivées comme texte, avec vérification stricte de la relocation et sans réécrire
les recettes existantes : [contrat de migration](../docs/src/pfe/code-relocation.md).

Attention : les six presets `run_single_ticker*` et `run_multi_ticker*` exécutent
une configuration fixe ; ils n'ont pas de parseur CLI et **`--help` ne doit pas
être utilisé pour les tester**. `compare_labels_vs_buyhold.py` est également un
script à paramètres fixes, sans parseur : ne pas lui passer `--help` pour un test.
Les autres options dépendent de chaque CLI.

[Inventaire exact des derniers déplacements](layout.json) ·
[Architecture](../docs/src/repo-structure.md) · [Tests](../tests/README.md)
