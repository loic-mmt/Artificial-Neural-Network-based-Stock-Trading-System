# Faits économiques, mesures et entrées GNN US

Suite disponible : [recherche complémentaire et features GNN v4](us-economic-gnn.md).
Les chiffres ci-dessous décrivent la version v3 conservée, pas la couverture v4.

Je transforme le [rapport de recherche](../../../deep-research-report.md) en données
structurées, sans confondre une ligne candidate, un fait revérifié et une
classification historiquement disponible. Le rapport original reste inchangé.
Les corrections et les URL reconstituées sont dans la curation séparée.

Les [classifications et sidecars v2](us-sector-relations.md), les OHLCV, les
features PFE précédentes et la collecte options ne sont pas modifiés. Aucun
benchmark ni appel LSE supplémentaire. Le détail des lacunes est dans
[l'inventaire de collecte restant](../../../plan/pfe/graph/us-gnn-evidence-backlog.md).

## Production locale

Production du **15 octobre 2026**, sur la même grille du **14 octobre 2025
inclus au 14 octobre 2026 exclu**.

| Mesure | Résultat |
| --- | ---: |
| Lignes candidates du rapport | 79 faits, six identités, trois événements |
| Lignes revérifiées | 50 : 48 faits et deux événements |
| Lignes partiellement vérifiées / encore candidates | 7 / 31 |
| Documents primaires dans la nouvelle curation | 31, en plus des 12 sources v2 |
| Faits normalisés ajoutés / économiques totaux | 99 / 130 |
| Faits totaux, avec classifications et instruments | 555 |
| Mesures économiques conservées séparément | 55 |
| Entités, instruments et contextes | 432 |
| Tickers avec au moins un fait économique documenté | 44 / 142 |
| Tickers sans fait économique vérifié | 98 |
| Colonnes hourly / lignes | 24 / 525 136 |
| Parquets hourly | 11 784 700 octets, **11,24 Mio** |
| États as-of effectivement recalculés | 25, puis diffusion sur les clés existantes |
| Classifications historiques qualifiées | 0 / 142 |
| Qualification PIT historique | Non |

Un ticker documenté peut n'avoir qu'une concentration anonyme, un fait de
production ou un partenariat. **44 tickers ne signifie ni 44 sous-graphes
complets ni 44 chaînes de fournisseurs nommés.** Les 99 ajouts sont des
faits atomiques, pas 99 lignes supplémentaires du rapport : une ligne peut
décrire plusieurs partenaires, mesures ou exercices.

Sous la convention de publication et l'expiration de 550 jours, **13 tickers**
ont encore une observation économique admissible à la fin du pilote :
T, VZ, BMY, PFE, BA, GE, LIN, AMAT, AMD, INTC, LRCX, MU, ORCL.
Ce nombre mesure la fraîcheur documentaire selon notre règle, **pas la
disparition réelle des autres relations économiques**. Il rend visibles les
mises à jour manquantes des rapports FY2024 plutôt que de les prolonger
indéfiniment.

## Tables, sans perte d'unité ou de sens

```text
data/derived/pfe-us-hourly/economic-facts-20251014-20261014-v3/
  facts.parquet
  measurements.parquet
  entities.parquet
  instruments.parquet
  sources.parquet
  report_candidates.parquet
  review_queue.parquet
  ticker_coverage.parquet
  graphs/<POLICY>_pilot_start.parquet
  graphs/<POLICY>_pilot_end.parquet
  exploratory/publication_proxy/<TICKER>.parquet
  remaining_work.json
  recipe.json
  manifest.json
  report.json
  validation.json
```

`facts` conserve sujet, objet, prédicat, périmètre, source, ligne du rapport,
période et fin d'observation, dates économiques si connues, publication,
réception réelle, vérification et état. Les lignes non revérifiées restent
dans `report_candidates` et `review_queue`, pas dans le graphe vérifié.
Les seules parties effectivement revérifiées d'une ligne partielle entrent
dans les faits ; le reste de la ligne demeure à instruire.

`measurements` ajoute opérateur, valeur exacte, estimation approximative,
bornes inclusives/exclusives, unité, dénominateur et valeur qualitative.

| Publication | Représentation |
| --- | --- |
| Exactement 12 % du CA net | `value=0.12`, unité fraction, dénominateur explicite. |
| Au moins 10 % | Borne basse 0,10 inclusive ; valeur exacte inconnue. |
| Plus de 10 % | Borne basse 0,10 exclusive ; pas de conversion en 10 % exact. |
| Environ 17 % | `estimate=0.17`, pas de valeur exacte inventée. |
| 50 à 60 % des coûts | Intervalle [0,50 ; 0,60], base coûts, pas CA ou capital. |
| 40 millions de dollars | Montant USD, jamais poids d'adjacence. |
| Tous les wafers dans un périmètre | Indication qualitative, pas 100 % de tous les achats de l'entreprise. |
| Chiffre absent | NaN, pas zéro. |

Les frais initiaux, investissements, revenus, paiements de profit sharing et
milestones conditionnels restent des métriques différentes. Un plafond par
indication ne devient pas un plafond global. Les 16 % combinés Boeing/Airbus
dans les ventes Collins ne sont ni 16 % pour chaque client ni un pourcentage
du CA consolidé RTX. Les catégories de clients DTI ne sont pas réparties
arbitrairement entre HAL, SLB, CVX, EOG et OXY.

Les clients anonymes ont des identifiants synthétiques propres à l'émetteur
et à la période. Deux clients anonymes de deux années ne deviennent pas la
même société. Les groupes agrégés sont distincts des contreparties nommées.
Pour les scalaires de concentration, la dernière période observée disponible
prime sur les comparatifs plus anciens : le maximum de FY2024 n'est pas
mélangé au maximum FY2025. Les mises à jour publiées dans les mêmes sources
Lam et NVIDIA ont ainsi été conservées avec leur exercice propre.

Les bornes, intervalles, montants et bases de partage sont illustrés notamment
par les [concentrations Qualcomm](https://www.sec.gov/Archives/edgar/data/804328/000080432824000075/qcom-20240929.htm),
les [accords BMS](https://www.sec.gov/Archives/edgar/data/14272/000001427225000039/bmy-20241231.htm)
et les [accords Vertex](https://www.sec.gov/Archives/edgar/data/875320/000087532025000053/vrtx-20241231.htm).

## Identités et graphe

`instruments` sépare titre et émetteur économique. GOOG/GOOGL pointent vers un
même proxy Alphabet ; BRK-A/BRK-B vers un même proxy Berkshire. BRK-A reste
dans la table d'identité locale mais n'a pas de sortie hourly. Les partenariats
legacy dupliqués entre deux classes sont coalescés. Ce mapping explicite actuel
ne prétend pas remplacer un historique juridique CIK/LEI/ISIN ou de corporate
actions.

Les types fournisseur, client/licencié, partenaire, détention, concurrence,
licence, distribution, franchise, financement, acquisition, JV et exposition
sont distincts. Le seuil de revenu client/licencié Qualcomm ne devient pas,
à lui seul, une preuve de fourniture physique. Le rôle d'une société de gaz
ou d'inspection de matériaux ne change pas son secteur principal.

`build_economic_graph` fournit des indices de nœuds, types d'arcs et identifiants
de faits. Les mesures sont jointes par identifiant, pas comprimées dans un
unique poids scalaire. Le poids de présence égal à un est un choix de message
passing, pas une fraction économique. Le modèle doit choisir ses types et
attributs explicitement ; **aucune modification automatique des entraînements
GNN existants**.

## Features hourly

Les 24 colonnes sont des agrégats du corpus documentaire partiel : neuf
comptages typés, part des contreparties hors univers, nombre de faits et de
sources, âge de la preuve, trois masques et huit agrégats de concentration
clients nommés/anonymes, exacts/approximatifs/bornés.

Un zéro de `gnn.documented.*` signifie zéro voisin **documenté de ce type**,
conditionnellement à une observation. Il ne prouve pas l'absence économique
de fournisseurs ou clients. Pour un émetteur sans observation, ces colonnes
restent NaN et `gnn.mask.observed=0`. Les valeurs de parts client sont celles
de l'entreprise qui publie son revenu : la part UCTT ne devient pas une part
du CA AMAT ou LRCX.

Les mesures détaillées de production, de financement ou de profit sharing
restent disponibles dans leur table ; elles ne sont pas toutes des colonnes
de modèle déjà branchées. HHI exact, centralités, deux sauts et propagation
d'exposition nécessitent une définition de graphe et de couverture explicite
avant leur ajout. Pas de HHI mondial Nike exact à partir de seulement trois
pays couvrant approximativement 95 % de sa production.
Les scalaires de parts client résument les valeurs ou bornes effectivement
connues du dernier exercice observé ; ils ne bornent pas le portefeuille
client complet, dont une partie peut rester inconnue.

## Horloges et versions

| Politique | Convention |
| --- | --- |
| `strict` | Réception/vérification réelles, nœuds disponibles ; historique pilote masqué. |
| `publication_proxy` | Publication prouvée, disponible au minuit NY suivant ; explicitement non-PIT. |
| `retrospective` | Consultation exploratoire des faits revérifiés, sans règle d'expiration ; aucune garantie de validité courante. |

Les trois politiques respectent les intervalles économiques renseignés et
les états. Les annonces n'activent pas automatiquement un contrat ; leur
inclusion est un paramètre explicite. Une terminaison/supersession connue
ne ressuscite pas l'ancien état après expiration de sa preuve. Les révisions
du même fait peuvent être regroupées par `series_id`.

Hors mode rétrospectif, expiration prudente après **550 jours** de publication,
ou de réception pour une preuve non datée en mode strict. Ce seuil est une
politique de qualité configurable, pas la date de fin d'un contrat. Une
nouvelle lecture d'un ancien document ne le rajeunit pas. L'âge augmente
entre les points de changement sans recalcul complet des faits.

La date de fin d'exercice, la date du dépôt et la date de réception ne sont
jamais interchangeables. Les dépôts ont été reconstitués via les index SEC,
ou une publication officielle datée. Pour Berkshire, la date du dépôt est
utilisée conservativement, sans prétendre être sa première diffusion publique.
Les URL, extraits courts et locateurs sont enregistrés ; leurs empreintes ne
sont pas présentées comme celles des documents intégraux, non archivés ici.

```python
from trading_system.data.economic_facts import read_economic_features

root = "data/derived/pfe-us-hourly/economic-facts-20251014-20261014-v3"
safe = read_economic_features(root, "QCOM")  # données historiques masquées
exploration = read_economic_features(root, "QCOM", policy="publication_proxy")
```

Une lecture directe sous `exploratory/` est une vue non-PIT. Le chargement
protégé vérifie l'empreinte du fichier et masque les colonnes historiques
dépendantes de cette importation. Il ne neutralise pas les protections v2.

## Exécution et validation

```powershell
.\.cache\pfe-hourly-venv\Scripts\python.exe scripts\pfe\graph\build_us_economic_facts.py --resume
```

Le lancement est déjà terminé. Reprise par manifest et SHA : aucun Parquet
réécrit si les entrées, le code et les versions n'ont pas changé. Un seul
écrivain par destination. La curation est dans
`configs/data/active/us_economic_facts_v1.json` ; changer cette version ou le code
impose une nouvelle destination.

Les tests couvrent les unités/bornes, les poids de groupes non distribués,
les classes d'actions, les inconnues, les publications futures, les horloges
NY/DST, l'expiration documentaire, les annonces et terminaisons, l'absence
de fuite depuis des événements futurs, la dernière période fiscale, la
parité entre états directs et diffusion, le loader strict, les checksums
et la reprise sans réécriture. Les anciennes régressions PFE/options sont
également vérifiées. Aucun résultat prédictif n'est revendiqué.

Validation finale : **152 cas distincts passent**, dont 30 nouveaux tests.
Suite projet Python 3.10 : 89 tests ; suite runtime PFE Python 3.13 : 93 tests,
avec les 30 nouveaux cas communs. Les 142 nouvelles sorties ont été relues :
525 136 clés identiques à v2, aucune valeur infinie, vue stricte historique
masquée. Dix-huit points réels sur QCOM, NVDA, LRCX, BMY, VZ et ADI donnent
exactement les états calculés directement à la décision. Reprise : zéro
Parquet réécrit. Empreintes des 142 sidecars v2 et des scripts figés options
inchangées ; collecteur et suiveur toujours actifs. Détail dans `validation.json`.

Une sortie intermédiaire de cette tâche a été conservée sous
`economic-facts-20251014-20261014-v3-draft-1809`, pas supprimée. Elle n'est
pas une entrée du jeu final et ne doit pas être fusionnée avec lui.
