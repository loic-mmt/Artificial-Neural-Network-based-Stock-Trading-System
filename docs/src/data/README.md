# Données marché et contexte macro

Collecte et préparation hors [PFE](../pfe/README.md) et
[news sentiment](../news-sentiment/README.md).

| Sujet | Référence |
| --- | --- |
| Prix des dix tickers et actualisation planifiée | [Mise à jour OHLCV](market/ticker-data-updates.md) |
| Macro et fondamentaux observés à la collecte | [Snapshots point-in-time](context/point-in-time-context.md) |
| Révisions macro américaines | [FRED / ALFRED](context/fred-alfred-vintages.md) |
| Révisions macro de la zone euro | [BCE RTD](context/ecb-rtd-vintages.md) |
| Univers US et ETF de contexte | [Protocole US existant](../../benchmarks/gnn/us-relational-market-benchmark.md) |
| Collecte et nettoyage | [Commandes](../../../scripts/data/README.md) |
| Sources souhaitées et limites | [Plan d'acquisition](../../plan/data/README.md) |

Les CLI sont dans `scripts/data/market/` et `scripts/data/context/` ;
leurs tests dans les mêmes domaines sous `tests/data/`.
Les anciens chemins plats sont supprimés ; utiliser les CLI de ces sous-dossiers.

Les modules métier, configurations, sorties et caches ne changent pas.
Une date d'observation n'est pas une date de publication : les vintages bruts
ne reçoivent pas d'heure inventée et les snapshots actuels ne sont pas
rétroactivement disponibles. Les contrôles existants restent inchangés.

Cette organisation ne démarre ni les téléchargements ni les ordonnanceurs.
Les liens de benchmarks vers des rapports sous `artifacts/` restent des sorties
locales optionnelles ; leur absence ne déclenche pas de recalcul.
