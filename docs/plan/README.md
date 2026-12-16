# Plans

Je conserve ici les hypothèses, l'ordre d'implémentation et les protocoles de lancement. Les conclusions sont dans [le suivi des benchmarks](../benchmark-summary.md).

Préparation des données et features : [plans PFE regroupés](pfe/README.md).

Collecte et études sentiment : [plans et manuel news sentiment](news-sentiment/README.md).

Marché et contexte macro : [plan d'acquisition](data/README.md).

Autres domaines : [labels](labels/README.md), [GNN](gnn/README.md),
[entraînement](training/README.md), [trading et états](trading/README.md).

| Sujet | Plan | État documenté |
| --- | --- | --- |
| Contreparties internationales GNN | [Collecte et features](pfe/graph/us-counterparty-features.md) | 87 séries hourly et features produites ; holding/filiale, devises et horloges séparées. [Production et limites](../src/pfe/graph/us-counterparty-features.md). |
| Compléter les features PFE US | [Inventaire avant production](pfe/us-pfe-completion.md) | Macro, références, qualité daily, politique, graphes et SEC produits ; intrabar en collecte/calcul reprenable. [État et limites](../src/pfe/us-pfe-completion.md). |
| Améliorations GRU et idées des papiers | [GRU optim](training/GRU_optim.md) | Plan conservé. Résultats 01 à 14 documentés séparément. |
| Contrat, branches et fusion multimodale | [Next steps](gnn/next_steps.md) | Contrat et branches disponibles. Les fusions prévues ne sont pas toutes validées. |
| Données LSE et sentiment | [Inventaire de collecte](data/data-acquisition-lse-sentiment.md) | Inventaire du 6 octobre 2026. Sources, priorités et contrôles PIT définis ; aucune collecte effectuée. |
| Couverture économique GNN US | [Preuves encore à récupérer](pfe/graph/us-gnn-evidence-backlog.md) | v6 : 142 avec réseau nommé en fin de replay ; NaN 19,02 %, 56 features hourly. Continuité et historique PIT encore incomplets. [Recherche par ticker et audit](../src/pfe/graph/us-economic-gnn-research-v6.md). |
| Pilote et benchmark news sentiment | [Pilote sentiment](news-sentiment/news-sentiment-pilot.md) | Collecte RSS réelle : 409 articles, scoring FinBERT et exports vérifiés. Alpha Vantage premium, arrêté après un appel. Historique couvert requis avant benchmark financier. |
| FNSPID sur le PC GPU | [Manuel Windows](news-sentiment/fnspid-pc-manual.md) | Deux CSV et checkpoint vérifiés sur le PC ; import dédié, scoring reprenable et lanceur exploratoire disponibles. Aucun résultat financier revendiqué. |
| Optimisation US multimodale | [P0 et suite](gnn/us-multimodal-optimization-plan.md) | P0 disponible ; suite conditionnée aux contrôles. |
| Features et gate marché | [Interaction](gnn/us-feature-gate-interaction.md) | Prêt, 12 variantes et 108 entraînements maximum, avec `identity_market` aux caps 32/64. Aucun résultat local trouvé. |
| StockMixer après l'open | [Protocole 12](training/stock-mixer-post-open.md) | Terminé ; [résultats](../benchmarks/gru-optim/12-stock-mixer.md). |
| Débruitage après l'open | [Protocole 13](training/denoising-post-open.md) | Terminé ; [résultats](../benchmarks/gru-optim/13-denoising.md). |
| Reset par attention | [Protocole 14](training/attention-reset-post-open.md) | Terminé ; [résultats](../benchmarks/gru-optim/14-attention-reset.md). |
| États de trade et de portefeuille | [S0-S3 overnight](trading/trade-state-overnight.md) | Terminé : 72 entraînements, 144 trajectoires ; [résultats](../benchmarks/trading/us-trade-state-overnight.md). |
| Gradients des états | [Détaché et TBPTT](trading/trade-state-gradients.md) | Terminé : 45 fits, 90 trajectoires. Pas de gain robuste ; S3 détaché conservé, TBPTT 40 challenger secondaire. |
| Spécialisation des décisions long/short | [Shorts après les gradients](trading/short-decision-benchmark.md) | Terminé : 81 fits, 99 encodeurs, 486 trajectoires et 324 contre-factuels. Pas de gain short robuste ; Long/Flat prioritaire comme contrôle. [Résultats](../benchmarks/trading/us-short-decisions.md). |

Les anciens plans dans `papers/old_docs/` restent des archives, pas une feuille de route actuelle. Je conserve leur contenu et leur emplacement.
