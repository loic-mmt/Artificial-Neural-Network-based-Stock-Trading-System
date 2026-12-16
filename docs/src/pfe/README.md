# Données et features PFE US

Point d'entrée de la préparation PFE : collecte, features, preuves et contrôles.
Les résultats financiers restent dans les [benchmarks](../../benchmarks/README.md) ;
les tâches restantes dans les [plans PFE](../../plan/pfe/README.md).

## État documenté et utilisation

| Domaine | Documentation de référence | Entrées exécutables |
| --- | --- | --- |
| OHLCV et intrabar | [Collecte hourly](ohlcv/us-hourly-pfe.md), [features annuelles et taille](ohlcv/us-hourly-pfe-features.md), [compléments intrabar/actions](us-pfe-completion.md) | `scripts/pfe/ohlcv/` |
| Options | [Collecte, reprise et limites](options/us-options-pfe.md) | `scripts/pfe/options/` |
| Contexte | [Marché, cross-section, régressions et calendrier](context/us-hourly-pfe-additional-features.md), [macro et SEC](us-pfe-completion.md) | `scripts/pfe/context/` |
| Graphe | [Recherche économique v6](graph/us-economic-gnn-research-v6.md), [contreparties internationales](graph/us-counterparty-features.md) | `scripts/pfe/graph/` |
| News | [Base intégrée](news/us-pfe-news-research-database.md), [revues et lecteur actuel](news/us-pfe-news-research-review.md) | `scripts/pfe/news/` |
| Orchestration commune | [Inventaire, production et validation](us-pfe-completion.md) | `scripts/pfe/` |

Les pages décrivent des captures datées, pas l'état instantané d'un téléchargement.
Les masques, horloges et limites point-in-time restent obligatoires : une preuve
actuelle ne devient pas automatiquement une information historiquement disponible.

## Historique conservé

- Graphe : [classification v2](graph/us-sector-relations.md),
  [faits v3](graph/us-economic-facts.md), [production v4](graph/us-economic-gnn.md),
  [recherche v5](graph/us-economic-gnn-research.md).
- News : [première collecte](news/us-pfe-news.md),
  [tri du rapport IA](news/news-research-triage.md),
  [première extension](news/us-pfe-news-research-extension.md).

Les chiffres des anciens lots restent dans leurs pages ; ils ne remplacent pas
ceux des versions plus récentes. Les rapports IA bruts restent dans `docs/` :
ils sont des entrées candidates, pas des faits validés.

## Organisation et compatibilité

- Documentation technique : `docs/src/pfe/{ohlcv,options,context,graph,news}/`.
- Plans : `docs/plan/pfe/` et `docs/plan/pfe/graph/`.
- Commandes : [catalogue des entrées PFE](../../../scripts/pfe/README.md).
- Tests : `tests/pfe/`, classés suivant les mêmes domaines.

Les implémentations vivent réellement dans les sous-dossiers de `scripts/pfe/`.
Les anciens chemins plats et leurs relais ont été supprimés ; les commandes et
imports internes ont été mis à jour. Les données et recettes scellées ne sont pas
déplacées ou réécrites.

Le [manifeste de migration](../../../scripts/pfe/layout.json) inventorie les
destinations et les sources v1 archivées avec leurs empreintes. Le
[contrat de relocation v2](code-relocation.md) exige une transformation mécanique
exacte avant de réutiliser leur identité de provenance dans une recette.
Les dossiers de scripts ne sont pas un package Python `pfe`, afin de ne pas
masquer la bibliothèque PFE.

La compatibilité conservée est celle d'avant la restructuration. Certains anciens
brouillons portent déjà des empreintes divergentes du code actuel ; leurs recettes
ne sont ni corrigées artificiellement ni présentées comme de nouveau reprenables.
