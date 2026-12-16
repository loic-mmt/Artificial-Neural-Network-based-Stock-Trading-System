# Secteurs, industries et relations économiques US

Complément du 15 octobre 2026 : [import contrôlé du rapport de recherche](us-economic-facts.md).
Les faits économiques sont enrichis dans une sortie v3 distincte ; cette
description et les fichiers v2 restent figés.

Je conserve les étiquettes source et distingue **classification**, **relation
économique documentée** et **exposition statistique**. Un fabricant de machines
pour semi-conducteurs ne devient pas une entreprise de matériaux parce que son
industrie contient le mot « Materials ».

## Résultat local

Production du **15 octobre 2026**, sur la même année que le
[pilote PFE](../ohlcv/us-hourly-pfe-features.md) : **14 octobre 2025 inclus →
14 octobre 2026 exclu**. Aucun appel LSE, aucun entraînement.

| Mesure | Résultat |
| --- | ---: |
| Classifications conservées / actions avec hourly | 143 / 142 |
| Secteurs principaux / industries internes | 11 / 60 |
| Buckets modifiés | 14 : dix erreurs + quatre précisions de taxonomie |
| Lignes hourly / colonnes supplémentaires | 525 136 / 172 |
| Parquets hourly supplémentaires | 241 010 060 octets, **229,85 Mio** |
| Matrice dense float64, hors clés | **689,11 Mio** |
| Colonnes entièrement vides / constantes globales | 0 / 2, les deux masques de politique |
| Graphe hétérogène : nœuds / relations | 232 / 318 |
| Relations de classification / économiques documentées | 286 / 32 |
| Documents primaires / actions couvertes par les faits économiques | 12 / 19 |
| Poids économiques chiffrés | Un : détention intégrale de Silfex par Lam |
| Projection actions, rétrospective | 2 412 arcs typés |
| Projection documentée, proxy publication à la fin du pilote | Neuf arcs |
| Arcs disponibles strictement avant la réception actuelle | Zéro |

La couverture des **relations économiques reste partielle** : 19/142 actions,
pas une base exhaustive des chaînes de fournisseurs. Une absence de relation
signifie « non documentée ici », pas « inexistante ».

Sortie versionnée :

```text
data/derived/pfe-us-hourly/sector-relations-20251014-20261014-v2/
  classifications.parquet
  classification_changes.parquet
  exploratory/features/<TICKER>.parquet
  exploratory/legacy_daily_sector_v2.parquet
  gnn/nodes.parquet
  gnn/relations.parquet
  gnn/security_pairs_retrospective.parquet
  gnn/security_pairs_publication_proxy_at_pilot_end.parquet
  gnn/sources.json
  gnn/coverage_limits.json
  gnn/statistical_features.json
  feature_inventory.parquet
  receipts/<TICKER>.json
  recipe.json
  report.json
```

Les anciens Parquets OHLCV, options et features ne sont pas remplacés. Les
117 colonnes de comparaison aux ETF déjà calculées sont réutilisables sans
recalcul ; leurs références et limites restent celles du
[complément PFE](../context/us-hourly-pfe-additional-features.md).

## Correction sans perte d'information

`trading_system.classification` devient le normaliseur commun au téléchargement
et aux features marché. Un bucket présent mais erroné ne court-circuite plus
la correction. `sector_raw`, `industry_raw` et `sector_bucket_raw` gardent les
valeurs originales ; les colonnes canoniques sont ajoutées séparément.

| Titres | Ancien bucket | Bucket corrigé |
| --- | --- | --- |
| AMAT, KLAC, LRCX | materials | technology |
| AEP, D, DUK, EXC, NEE, SO, SRE | unknown | utilities |
| DIS, GOOG, GOOGL, NFLX | telecom | communication_services |

Le secteur source explicite prime sur un mot de l'industrie. En son absence,
les règles d'industrie servent de repli ; un conflit est signalé. Banques et
assurances restent des sous-groupes du parent `financial_services` ; les vrais
opérateurs télécom conservent `telecom` sous `communication_services`.
L'industrie détaillée reste disponible : aucune fusion générale en onze seuls
labels. Version, origine de décision et indicateurs de correction sont exportés.

C'est une **taxonomie interne**, pas une classification GICS officielle sous
licence ni un historique vérifié par émetteur. La distinction entre secteur
principal et niveaux détaillés est cohérente avec la
[méthodologie GICS](https://www.msci.com/indexes/documents/methodology/0_MSCI_Global_Industry_Classification_Standard_GICS_Methodology_20240801.pdf) ;
les affectations locales proviennent du fichier daily existant.

## Features sur l'année

| Bloc | Colonnes | Convention |
| --- | ---: | --- |
| Cross-section secteur | 42 | Six métriques, six statistiques et un masque par métrique. |
| Cross-section industrie | 42 | Même calcul, cohortes plus fines. |
| Pairs secteur / industrie | 12 | Rendement intrabar, breadth, nombre de pairs, bêta/corrélation sur 60 observations, rendement excédentaire. |
| Secteur / industrie / sous-groupe | 74 | 11 + 60 + 3 indicatrices, sans numéro de classe ordonné. |
| Masques de politique | 2 | Historique connu / vue rétrospective. |

Les statistiques cross-section utilisent l'adaptateur de formule PFE déjà
testé contre le package : rang percentile, z-score, écart à la moyenne,
moyenne, écart-type et effectif. Elles nécessitent au moins deux observations
finies. Pour les métriques glissantes, même instant de fin **et même instant
de début** : pas de comparaison d'horizons incompatibles.

Les rendements de pairs excluent toujours l'action elle-même ; un singleton
reste NaN avec zéro pair. Bêta et corrélation utilisent des rendements hourly
appariés, jamais un hourly face à un daily. Fenêtre complète de 60 observations,
sans remplissage des heures absentes. Les 59 premières lignes peuvent manquer :
pas d'amorçage rétrospectif hors de cette nouvelle année de référence.
Les clés restent `timestamp`, `ticker`, `structural_bar_close` ; les features
de la bougie ne sont exploitables qu'après sa clôture structurelle.

Le bloc daily historique est aussi corrigé dans **un nouveau fichier** :
34 222 lignes sur 142 titres, 45 colonnes sectorielles, jusqu'au 29 septembre
2026, limite du daily local. Il utilise 250 observations de préfixe par titre.
Il ne remplace pas un fichier hourly et n'allonge pas artificiellement le daily.
Les prochaines générations des features étendues utilisent le mapping corrigé
et les agrégats sectoriels hors action ; les anciens résultats de benchmark
ne sont donc pas directement interchangeables avec cette nouvelle recette.

## GNN : garder les types, les sources et les inconnues

Le graphe complet conserve les actions, sociétés externes, secteurs, industries
et matériaux. Par exemple : `LRCX → détient → Silfex → matériau → silicium`.
L'appartenance au secteur technologie reste un autre arc. Le lien matériau
n'est ni une appartenance au secteur matériaux ni un fournisseur déduit.

| Source primaire | Faits retenus, avec périmètre |
| --- | --- |
| [Silfex](https://www.silfex.com/company/) | Filiale de Lam ; composants en silicium et travail du carbure de silicium. |
| [Rapport KLA 2026](https://ir.kla.com/sec-filings/annual-reports/content/0001193125-26-397978/0001193125-26-397978.pdf) | Contrôle des matériaux ; inspection silicium, SiC et GaN, pas production de ces matériaux. |
| [Rapport Applied Materials 2025](https://ir.appliedmaterials.com/static-files/115198bd-424c-4a9e-9e40-6f4ce2497e81) | Équipements pour la fabrication de semi-conducteurs. |
| [Linde, 29 avril 2025](https://www.linde.com/news-and-media/2025/linde-to-expand-supply-of-industrial-gases-to-samsung-in-south-korea) | Fourniture au site Samsung de Pyeongtaek ; gaz et extension annoncée distingués. |
| [Applied Materials EPIC, 12 octobre 2026](https://ir.appliedmaterials.com/news-releases/news-release-details/applied-materials-unveils-5-billion-epic-center-silicon-valley/) | Dix partenariats industriels, dont Intel et Micron. |
| [Microsoft–NVIDIA, 18 mars 2024](https://news.microsoft.com/source/2024/03/18/microsoft-and-nvidia-announce-major-integrations-to-accelerate-generative-ai-for-enterprises-everywhere-2/) | Collaboration technologique. |
| [Oracle–AMD, 14 octobre 2025](https://www.oracle.com/news/announcement/ai-world-oracle-and-amd-expand-partnership-to-help-customers-achieve-next-generation-ai-scale-2025-10-14/) | Partenariat ; capacités futures non déclarées livrées. |
| [Salesforce–Google, 24 février 2025](https://investor.salesforce.com/news/news-details/2025/Salesforce-and-Google-Bring-Gemini-to-Agentforce-Enable-More-Customer-Choice-in-Major-Partnership-Expansion/default.aspx) | Même fait économique pour les proxies GOOG et GOOGL, pas deux contrats. |
| [Adobe–Microsoft, 4 avril 2025](https://business.adobe.com/blog/adobe-microsoft-partnership-at-adobe-summit-2025) | Partenariat technologique. |
| [Bristol Myers Squibb–Pfizer, 17 juillet 2025](https://news.bms.com/news/details/2025/Bristol-Myers-Squibb-and-Pfizer-Announce-Direct-to-Patient-Eliquis-apixaban-Option/default.aspx) | Alliance Eliquis, pas l'ensemble des activités. |
| [Equinix–Microsoft](https://www.equinix.com/partners/microsoft-azure) | Connectivité Azure ; publication non datée. |
| [GE Aerospace–Boeing, 12 mai 2025](https://www.geaerospace.com/news/articles/steeled-action-ultra-hardy-ge9x-has-begun-rolling-production-line) | Moteur GE9X et production du 777X. |

Chaque fait conserve URL, extrait court, identifiant stable, réception/vérification,
date de publication si attestée, périmètre, état et base du poids éventuel.
Le SHA de l'extrait n'est **pas** présenté comme celui du document intégral.
La curation est dans `configs/data/active/us_economic_relations_v1.json`.
L'absence de chiffre reste NaN ; aucun partage arbitraire du chiffre d'affaires.
Un poids d'adjacence égal à un signifie présence pour l'algorithme, pas exposition
économique à 100 %.

La projection actions conserve les types : 2 050 arcs de même secteur,
352 de même industrie, neuf partenariats et un fournisseur. Les relations
fournisseur/détention restent orientées ; le message retour est un choix explicite
du modèle. Les nœuds sans prix, dont BRK-A, restent dans l'inventaire mais pas
dans la projection de l'univers hourly.

`build_typed_snapshot` conserve les types et masques de poids. Le pont
`stock_graph_snapshot` vers le GNN existant exige **un type de relation explicite**
et refuse les projections non-PIT sauf opt-in. Ces exports ne branchent pas
silencieusement tous les types sur un unique graphe de corrélation et ne
modifient aucun benchmark déjà lancé.

## Disponibilité : trois politiques distinctes

Les métadonnées sectorielles locales sont un snapshot statique sans historique
de publication. `valid_from` reste inconnu : je ne crée pas une fausse date de
classification en 2005 ou au début du pilote.

| Politique | Utilisation |
| --- | --- |
| `strict`, défaut | Réception réelle et nœuds disponibles avant la décision. Aucun arc dans l'année pilote ; features dépendantes masquées. |
| `publication_proxy` | Faits économiques datés seulement, à minuit New York le lendemain de la publication. Exploration explicitement non-PIT, pas preuve de disponibilité historique. |
| `retrospective` | État documenté actuel appliqué au passé ; utile pour l'analyse exploratoire, pas pour certifier un backtest causal. |

Les annonces restent archivées avec `state=announced`, mais sont exclues de la
topologie par défaut. Une page non datée n'est pas rétrodatée. La curation n'est
pas une série complète des résiliations ou évolutions de contrats : le proxy de
publication ne suffit pas à affirmer la validité historique d'une relation.

Chargement protégé des sidecars, avec vérification SHA :

```python
from trading_system.data.economic_relations import read_sector_features

directory = "data/derived/pfe-us-hourly/sector-relations-20251014-20261014-v2"
safe = read_sector_features(directory, "AMAT")  # historique masqué
exploration = read_sector_features(directory, "AMAT", policy="retrospective")
```

Un `read_parquet` direct sous `exploratory/` lit volontairement la vue non-PIT.
Avant entraînement historique qualifié : collecter les classifications datées
et les versions complètes des relations, puis refaire les snapshots as-of.
Les propriétés du titre actuel ne suffisent pas à résoudre les changements
historiques d'émetteur ou de symbole. Aucun poids économique ne doit être estimé
avec une régression qui regarde le futur ; filtrage de covariance sur TRAIN seul.

## Exécution et contrôles

La production est déjà terminée. Reprise vérifiée, sans recalcul des Parquets
par titre :

```powershell
.\.cache\pfe-hourly-venv\Scripts\python.exe scripts\pfe\graph\build_us_sector_gnn_features.py --resume
```

La recette fige les entrées, la curation, les sources de code, les versions
numériques et l'instant de réception. Un seul écrivain par destination.
Changer la curation ou le code impose une nouvelle destination ; ne pas
écraser le snapshot connu pour améliorer artificiellement le passé.

Les tests couvrent l'identité des normaliseurs, les anciennes valeurs préservées,
les singletons, l'exclusion de soi, les cohortes temporelles, les horloges
NY/DST, les endpoints non résolus, les dates futures, les poids inconnus,
les annonces, les projections typées et le masquage historique par défaut.
Les relectures réelles contrôlent les clés et empreintes des 142 sorties.
La collecte options et son suiveur restent inchangés et actifs.

Validation : **244 cas de test distincts passent**. Trois suites de 53,
128 et 95 tests, dont 32 cas communs entre les suites Python 3.10 et 3.13.
La reprise n'a réécrit aucun des 142 Parquets par titre. Les empreintes des
142 ajouts locaux précédents et des scripts figés du collecteur sont intactes.
Les avertissements pandas/PyTorch existants ne bloquent pas les tests.
Le détail est conservé dans `validation.json` à la racine de la sortie.
