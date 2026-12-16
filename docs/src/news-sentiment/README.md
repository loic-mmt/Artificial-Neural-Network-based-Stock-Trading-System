# News sentiment : FNSPID, FinBERT et RSS

Ce bloc concerne le sentiment et ses contrôles expérimentaux.
Les [news structurées PFE](../pfe/README.md) restent séparées.

| Besoin | Référence |
| --- | --- |
| Contrat de données, couverture, scoring et export | [Intégration FinBERT](news-sentiment-integration.md) |
| Collecte pilote et précautions PIT | [Plan sentiment](../../plan/news-sentiment/news-sentiment-pilot.md) |
| Préparation et commandes FNSPID | [Manuel PC](../../plan/news-sentiment/fnspid-pc-manual.md) |
| Résultats et limites | [Benchmarks sentiment](../../benchmarks/news-sentiment/README.md) |
| Commandes regroupées | [Scripts](../../../scripts/news_sentiment/README.md) |

Les anciens chemins plats sont supprimés ; les implémentations CLI sont dans
`scripts/news_sentiment/`.
Tests : `tests/news_sentiment/`, avec sous-dossiers `fnspid/` et `pilot/`.

Les modules métier, données, configurations et caches restent à leurs chemins
d'origine. Déplacer les CLI ne transforme pas un backfill exploratoire en
historique point-in-time et ne déclenche aucun recalcul.
