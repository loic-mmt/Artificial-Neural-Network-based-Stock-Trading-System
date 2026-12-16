# Commandes de collecte marché et contexte

| Dossier | Commandes |
| --- | --- |
| `market/` | Collecte OHLCV générale/US/CAC 40, mise à jour des dix tickers et nettoyage |
| `context/` | ETF US, snapshots macro/fondamentaux, vintages FRED/BCE et enrichissement local |

Depuis la racine du dépôt :

```powershell
.\.venv\Scripts\python.exe scripts\data\market\download_us_benchmark_data.py --help
.\.venv\Scripts\python.exe scripts\data\context\download_fred_vintages.py --help
```

Les implémentations vivent dans ces sous-dossiers. Les anciens chemins plats
sous `scripts/` ont été supprimés ; utiliser les commandes ci-dessus et les
imports `scripts.data.market.*` ou `scripts.data.context.*`.

Aucun téléchargement ni ordonnanceur n'est lancé par un simple import.
Les choix de fournisseurs, paramètres, horaires et emplacements des sorties
restent ceux des implémentations existantes. Les modules métier de
`src/trading_system/`, configurations, archives et caches ne sont pas déplacés.
La restructuration ne certifie pas la fraîcheur des données déjà présentes.

Les acquisitions PFE et news sentiment restent dans leurs propres dossiers.
Ne pas ajouter de `__init__.py` ici : ces dossiers sont des espaces de commandes,
pas un nouveau package de données.

[Documentation](../../docs/src/data/README.md) ·
[Plan de collecte](../../docs/plan/data/README.md) ·
[Inventaire des déplacements](layout.json)
