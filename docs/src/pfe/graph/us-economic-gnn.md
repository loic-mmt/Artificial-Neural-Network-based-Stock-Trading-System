# GNN US : preuves économiques et features hourly

Suite : [recherche par ticker et audit des NaN v5](us-economic-gnn-research.md).
Les chiffres de cette page décrivent le snapshot **v4 conservé**.

Je complète les [faits v3](us-economic-facts.md) par une recherche indépendante
sur des publications officielles et des dépôts SEC. Les deux rapports fournis
restent des documents candidats : je ne certifie pas automatiquement toutes
leurs assertions. La [curation versionnée](../../../../configs/data/archive/us_economic_gnn_v2.json)
porte les sources et les assertions effectivement retenues.

Les prix, les anciennes features PFE, les sidecars secteurs v2 et faits v3,
le collecteur options et son suiveur restent inchangés. Aucun appel LSE,
aucune inférence texte et aucun entraînement supplémentaire.

## Production du 15 octobre 2026

Même grille : **14 octobre 2025 inclus au 14 octobre 2026 exclu**.

| Mesure | Résultat |
| --- | ---: |
| Sources officielles supplémentaires | 105 |
| Assertions supplémentaires revérifiées | 185 |
| Faits économiques, toutes versions documentaires | 315 |
| Faits totaux, instruments et classifications compris | 740 |
| Mesures avec unité, opérateur et dénominateur | 114 |
| Entités, instruments et contextes | 522 |
| Tickers avec au moins un fait dans le corpus | 142 / 142 |
| Tickers observés au moins une fois dans le replay annuel | 125 / 142 |
| Tickers avec réseau nommé au moins une fois dans ce replay | 115 / 142 |
| Tickers observés en fin de pilote | 109 / 142 |
| Tickers avec réseau nommé en fin de pilote | 100 / 142 |
| Sidecars hourly / colonnes numériques / lignes | 142 / 56 / 525 136 |
| Parquets hourly | 19 638 234 octets, **18,73 Mio** |
| États documentaires calculés puis diffusés | 164 |
| Classifications historiques certifiées | 0 / 142 |
| Qualification point-in-time historique | Non |

**Un fait par ticker n'est pas une couverture complète.** Il peut s'agir
d'un ancien accord, d'une concentration anonyme, d'une mesure d'exploitation,
d'un événement de structure ou d'un partenariat social. Les chiffres de replay
utilisent les publications datées et la censure documentaire de 550 jours ;
ils ne prouvent ni la persistance ni la disparition réelle des contrats.

Les 17 tickers sans observation admissible sur toute l'année sont :
ADI, AMGN, C, CMCSA, COP, COST, DIS, FCX, GILD, HSY, MCHP, MO, NFLX, SHW,
SRE, SYK et TJX. Certains ont une page actuelle non datée ; d'autres une
preuve trop ancienne ou seulement une annonce. Leurs inconnues restent
NaN avec masques, pas des absences économiques égales à zéro.

## Recherche et corrections

La recherche ajoute des relations opérationnelles, financières et de propriété
hors technologie : bailleurs et locataires, banques et entreprises financées,
réseaux de soins, collaborations pharmaceutiques, utilities, transport,
fournisseurs industriels et structures de filiales.

| Cas | Traitement retenu |
| --- | --- |
| Abbott | Les 5,4 Md$ de dispositifs médicaux et les 16,2 % de croissance Diabetes Care appartiennent au T3 2025, pas au T4. Publication annuelle : 22 janvier 2026. |
| Parker–Filtration Group | Clôture le 13 août 2026, pas le 6 août. |
| Honeywell | Aerospace devient indépendant le 29 juin 2026. L'attribution à l'ancien périmètre HON du contrat défense est censurée après publication de la séparation ; cela ne signifie pas résiliation du contrat. |
| Goldman/Chase–Apple | Goldman continue d'exploiter Apple Card pendant la transition ; l'annonce du futur émetteur Chase n'active pas tous les comptes JPM immédiatement. |
| Target–Ulta | Fin annoncée en août 2026, sans jour attesté. Censure prudente pendant le mois incertain, borne supérieure au 1er septembre ; pas de faux jour exact. |
| UNP–NSC | L'accord opérationnel intermodal de septembre 2025 est distinct du projet de fusion : il ne prouve pas la clôture de la fusion. |
| KMB–Suzano | Annonce conditionnelle de juin 2025 et démarrage d'Arbex en juillet 2026 conservés séparément. |
| P&G | Le nombre de partenaires anonymes est séparé des fournisseurs effectivement nommés dans les awards. |
| TI–HP | Les partenaires nommés de TI et les options de processeurs des PC HP ne deviennent pas automatiquement des contrats d'approvisionnement physique directs. |

Exemples de preuves : [Parker](https://investors.parker.com/news-events/press-releases/detail/510/parker-completes-acquisition-of-filtration-group-corporation),
[Honeywell](https://www.honeywell.com/us/en/news/press-releases/2026/06/honeywell-technologies-launches-independent-pure-play-automation-company-following-honeywell-aerospace-spin-off),
[Prologis](https://ir.prologis.com/financials/sec-filings/content/0000950170-25-096077/pld-ex99_1.htm),
[American Tower](https://americantower.gcs-web.com/sec-filings/sec-filing/10-k/0001053507-26-000035),
[PNC](https://pnc.mediaroom.com/2025-07-22-PNC-Bank,-Coinbase-Announce-Strategic-Partnership-to-Advance-Digital-Asset-Solutions-and-Expand-Banking-Services)
et [TSMC](https://pr.tsmc.com/english/news/3274).

## Features et canaux

Les **24 colonnes v3** sont recalculées sur le corpus enrichi : comptages
typés, couverture, fraîcheur et concentrations de clients documentées.
Les **32 colonnes nouvelles** portent le préfixe `gnn.network.`.

| Bloc | Colonnes nouvelles | Interprétation |
| --- | ---: | --- |
| Structure | 10 | Degrés total/entrant/sortant/interne/externe, voisins à deux sauts hors soi et voisins directs, taille de composante, clustering, PageRank, degré moyen des voisins. |
| Voisins communs | 3 | Nombre d'émetteurs partageant au moins un fournisseur, client ou partenaire documenté. |
| État et fraîcheur | 7 | Annonces, attributions en transition, arcs dirigés, faits de moins de 30/90 jours, âges min/max des preuves. |
| Masques | 2 | Réseau nommé observé ; identité historiquement qualifiée, toujours 0 ici. |
| Familles de relations | 10 | Supply, commercial, technologie, financier, détention, recherche, partenariat, exposition, social et marketing. |

Les degrés et centralités décrivent **le corpus partiel observé**, pas le réseau
économique mondial. PageRank et clustering utilisent une projection non
pondérée et non orientée des liens nommés admissibles ; les arcs exportés
conservent, eux, leur sens et leur type. Les familles social, marketing et
exposition sont exclues du message passing par défaut.

Un fournisseur de locaux est conservé dans `commercial:supplier`, distinct
de `supply:supplier`. Une intégration de processeur est une exposition
technologique, pas une preuve de fourniture directe. Les trois projections
de voisins communs sont des liens dérivés explicitement nommés, jamais des
contrats supplémentaires inférés.

Les colonnes sont en **float32**. Pas de normalisation globale ni de filtrage
de covariance sur l'ensemble de l'année : sélection et standardisation devront
être ajustées sur TRAIN seul avant un benchmark.

## Entrées du GNN

```text
data/derived/pfe-us-hourly/economic-gnn-20251014-20261014-v4/
  facts.parquet, measurements.parquet
  entities.parquet, instruments.parquet, sources.parquet
  report_candidates.parquet, inherited_review_queue.parquet
  feature_states.parquet, ticker_coverage.parquet
  graphs/<POLICY>_<pilot_start|pilot_end|receipt>.parquet
  stock_projections/<POLICY>_<pilot_start|pilot_end|receipt>.parquet
  exploratory/publication_proxy/<TICKER>.parquet
  remaining_work.json, recipe.json, manifest.json, report.json, validation.json
```

Le graphe hétérogène fournit `node_ids`, `edge_index`, `edge_type`, un
vocabulaire de types **stable entre dates** et quatre attributs de transport :
présence documentaire, âge de publication, masque de cet âge et nombre de
sources justificatives. L'âge inconnu utilise un zéro de transport avec
masque 0 ; ce zéro ne signifie pas une preuve fraîche.

Les quantités économiques restent en table longue via `edge_measurements` :
unité, opérateur, bornes, dénominateur, période et source sont conservés. Le
poids de présence 1 ne devient jamais une fraction de revenu ou une dépense.
Les pourcentages d'AMT sont ceux de son CA ; les pourcentages de loyers PLD/O
ne sont pas des parts du CA consolidé de leurs locataires.

GOOG et GOOGL reçoivent le même état économique, sans doubler l'émetteur.
Le pont optionnel vers le GNN actions existant exige un canal explicite et
refuse plusieurs classes du même émetteur par défaut. Une réplication entre
instruments requiert un choix explicite ; le graphe hétérogène permet de
partager un seul embedding économique sans ce double comptage.

```python
from trading_system.data.economic_gnn import read_features, read_graph

root = "data/derived/pfe-us-hourly/economic-gnn-20251014-20261014-v4"
safe = read_features(root, "AMT")  # historique masqué par défaut
exploration = read_features(
    root, "AMT", policy="publication_proxy", allow_non_pit=True,
)
graph = read_graph(
    root, "2026-10-13T20:00:00Z",
    policy="publication_proxy", allow_non_pit=True,
    families=["supply", "commercial", "technology", "financial", "ownership"],
)
```

Le pont actions est `stock_graph_snapshot(root, tickers, decision_at,
channel="shared_supplier", policy="publication_proxy", allow_non_pit=True)`.
Il fournit le `GraphSnapshot` du projet pour un canal unique, avec des poids
de présence. Aucun lanceur d'entraînement n'est modifié ou lancé implicitement.

Pour une boucle d'entraînement, je charge le corpus une seule fois :

```python
from trading_system.data.economic_gnn_store import EconomicGraphStore

store = EconomicGraphStore(root, policy="publication_proxy", allow_non_pit=True)
graph = store.graph("2026-10-13T20:00:00Z")
next_graph = store.graph("2026-10-13T21:00:00Z")
# Même état documentaire : une seule reconstruction, âge actualisé à chaque appel.
```

Les empreintes sont vérifiées au chargement, sans relire les fichiers à chaque
barre. Le cache conserve les changements de disponibilité, expiration et
validité économique ; une nouvelle version du corpus nécessite un nouvel
objet. Les tableaux retournés sont copiés pour éviter qu'une mutation du
modèle n'altère les décisions suivantes. Les familles sont figées par objet.

## Horloges, limites et reprise

`strict` utilise les réceptions réelles : toutes les observations du pilote
précèdent cette recherche et restent masquées. `publication_proxy` utilise le
minuit New York suivant une publication attestée, sans inventer la date d'une
page actuelle. `retrospective` reste une consultation exploratoire, pas une
garantie de validité actuelle. Une source vieille de plus de 550 jours n'est
pas rafraîchie par une nouvelle lecture.

Les durées contractuelles publiées sont conservées en mesures. Quand leur
point de départ contractuel n'est pas connu, elles ne sont pas transformées
en jour de fin inventé et ne contournent pas la censure prudente par défaut.
Les annonces sont comptées séparément et n'activent pas la topologie.

Les CIK courants du rapport 2 restent des candidats d'identité, pas un security
master historique nouvellement certifié. Le téléchargement direct du mapping
SEC a répondu HTTP 403 ; aucune identité n'a été reconstituée arbitrairement.
Les alias émetteur/instrument connus restent explicitement des proxies.

Chaque source conserve URL, locateur et résumé rédigé avec empreinte. Cette
empreinte n'est pas présentée comme celle du document primaire intégral : les
archives complètes et leur historique de versions restent à compléter. Les
38 anciennes lignes en attente sont conservées séparément ; les nouvelles
assertions admises ne certifient pas en bloc leurs lignes d'origine.

```powershell
.\.venv\Scripts\python.exe scripts\pfe\graph\build_us_economic_gnn.py --resume
.\.venv\Scripts\python.exe scripts\pfe\graph\validate_us_economic_gnn.py
```

Ces commandes utilisent les chemins par défaut du lanceur courant,
désormais v5 ; les lectures d'un snapshot existant utilisent son chemin explicite.

Reprise complète : vérification des empreintes, **aucun recalcul de features**
et aucune réécriture des Parquets. Entrées/code différents : nouvelle
destination requise. Le calcul initial travaille sur 164 points de changement,
pas sur 525 136 graphes indépendants ; les âges sont ensuite actualisés sur
chaque barre sans reconstruire la topologie.

La reprise v4 a été contrôlée avant la continuation v5 : **169 Parquets**,
dates de modification et tailles inchangées. Le lanceur courant cible v5 ;
reproduire une ancienne recette exige également sa version de code figée.

Les sorties de mise au point `v4-initial`, `v4-partial`, `v4-partial-2`
et `v4-pre-expiry-fix` restent séparées ; elles ne sont pas des entrées du jeu final.

## Validation

Les suites ciblées passent : **96 tests** dans l'environnement projet Python
3.10 et **67** dans l'environnement PFE Python 3.13. Les 20 nouveaux cas étant
communs aux deux suites, cela représente **143 cas distincts**, pas 163.
Les avertissements pandas existants ne bloquent pas ces contrôles.

Les tests couvrent notamment les types d'arcs stables entre dates, les classes
d'actions, les annonces, la non-rétroactivité des changements de périmètre,
les fins à jour incertain, les voisins communs, la séparation des unités,
les horloges ISO/DST, les inconnues, les fichiers altérés et les fuites futures.
Le scénario complet teste aussi le pont vers le GNN actions et la reprise.
Le contrôle réel a détecté un arrondi de `total_seconds` à la frontière des
550 jours : `+1 ns` était encore arrondi au seuil. Le sélecteur v4 impose
désormais une comparaison exacte de durées avant la diffusion du cache.
Ce correctif évite de conserver temporairement un arc expiré et de fausser
les centralités d'autres entreprises. La version v3 conservée n'est pas réécrite.

`validation.json` enregistre la relecture des 142 sorties : mêmes clés que
v3, float32, aucune infinité, historique strict masqué, 24 points as-of
comparés au calcul direct et égalité des features économiques GOOG/GOOGL
sur leurs clés communes. Les empreintes des six scripts figés sont contrôlées.
