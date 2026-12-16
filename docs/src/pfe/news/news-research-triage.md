# Recherche news : tri et usages pour les features

Audit du **16 octobre 2026** du [rapport IA brut](../../../news-research.md).
Original conservé intégralement. Les répétitions exactes sont retirées de la
vue de travail ; les compléments et variantes restent traçables par ligne.
**Candidats de recherche, pas nouveaux faits validés ni corpus FinBERT prêt.**

Mise à jour : l'[intégration versionnée](us-pfe-news-research-database.md)
est effectuée depuis cet inventaire : candidats toujours isolés, 135 articles
et 153 faits revus au total, dont 91 articles et 106 faits nouveaux. Les chiffres
ci-dessous décrivent le tri initial, pas une admission automatique du rapport.

## Résultat du tri

| Élément | Résultat |
| --- | ---: |
| Rapport original | 16 620 lignes ; 5 181 362 octets |
| Sections sociétés / sociétés distinctes | 148 / 141 |
| Lignes d'événements extraites | 7 172 |
| Répétitions exactes normalisées retirées | 112 |
| Candidats dédoublonnés conservés | 7 060 |
| URLs candidates distinctes, paramètres de suivi retirés | 5 469 |
| Groupes de variantes possibles à revoir | 42 |
| Lignes de tables événements non interprétées | 0 |
| Titres de l'univers avec candidats via leur émetteur | 142 / 142 |
| Version Markdown allégée | 2 403 376 octets, environ 54 % plus petite |

Les sept sections recommencées concernent **EOG, OXY, SLB, VLO, ROST, SBUX,
TJX**. Elles ne sont pas toutes des copies identiques : supprimer la seconde
section entière aurait perdu des compléments. Une URL commune ne suffit pas
non plus à fusionner résultats, guidance, rachat d'actions et acquisition.

**GOOGL n'est pas un trou de société** : le rapport GOOG traite Alphabet,
émetteur commun. On conserve une information société avec deux routes vers
les classes d'actions, pas deux news indépendantes.
Un événement propre à une classe d'actions devra néanmoins conserver son
périmètre : l'inventaire société ne justifie pas de copier un split ou un
prix par action d'une classe vers l'autre.

Les 7 060 candidats ne sont **pas** 7 060 événements économiques distincts
certifiés. Les rapprochements entre tickers et entre sources doivent encore
être revus. Les étiquettes du rapport donnent 4 825 `confirmed`,
2 177 `announced_plan`, 58 `rumor` : ce sont les affirmations de l'IA, pas une
validation apportée par cet audit.

## Fichiers propres

Les exports sont dans
`artifacts/research/news-research/f42d201c4a0c/` :

- [Version Markdown allégée, par ticker](../../../../artifacts/research/news-research/f42d201c4a0c/cleaned.md).
- [Candidats complets dédoublonnés](../../../../artifacts/research/news-research/f42d201c4a0c/candidates.csv).
- [Inventaire des 142 tickers](../../../../artifacts/research/news-research/f42d201c4a0c/ticker_inventory.csv).
- [Catalogue des URLs à récupérer ou vérifier](../../../../artifacts/research/news-research/f42d201c4a0c/sources.csv).
- [Synthèse chiffrée](../../../../artifacts/research/news-research/f42d201c4a0c/report.json).

Parquets équivalents, `occurrences.parquet`, `possible_variants.parquet`,
`sections.json`, recette et manifest SHA-256 complètent ces exports. Chaque
occurrence conserve ligne d'origine, hash de ligne, champs et libellés annexes.
Les codes de sources ne sont résolus qu'à l'intérieur de la même réponse
société, et seulement sans ambiguïté. **64** routes abrégées ont ainsi été
récupérées ; deux lignes AEP citent encore `AEP-008` sans URL résolue.

Le tri ne remplace ni le [lot PFE admis](us-pfe-news.md), ni ses dates,
ni les features OHLCV/options. Aucun nouveau fait n'a été promu en production.
Cette dernière phrase concerne l'étape de tri seule ; la publication contrôlée
ultérieure est décrite dans la mise à jour ci-dessus.

## Ce qui peut alimenter nos features

| Bloc | Matière disponible | Utilisation après qualification |
| --- | --- | --- |
| **D — événements** | 656 résultats, 625 guidances, 664 réglementations, 431 acquisitions, 414 changements de direction, 263 litiges, 137 ruptures, 17 restrictions export, 1 017 lancements, 55 macro et 2 781 `other`. | Comptages par type/statut sur 7/30 jours, récence, jalons et mises à jour ; déduplication d'événement et couverture explicites. |
| **C — finances textuelles** | Parmi résultats/guidances : indices de 550 revenus, 349 EPS, 30 capex, 24 FCF, trois marges opérationnelles et quatre marges brutes. Plusieurs indices peuvent concerner la même ligne. | Déclarations actual/guidance/estimate séparées ; métrique, période, devise, échelle, segment et base GAAP/non-GAAP vérifiés. Ces indices ne sont pas des observations financières validées ni les 162 colonnes PFE remplies. |
| **A — relations GNN** | Partenariats, clients/fournisseurs possibles, licences, contrats, acquisitions et scissions nommés. | Arêtes typées et orientées avec preuve ; annonce et prise d'effet distinctes. Une co-mention ne prouve aucune relation commerciale. |
| **B — expositions** | Pays, produits et secteurs cités dans les tableaux. | Pistes de recherche uniquement. Un pays mentionné ne prouve ni revenu géographique ni dépendance d'approvisionnement. Aucun poids économique inventé. |
| **Macro partagé** | Communiqués de banques centrales et annonces réglementaires transversales. | Une observation macro, liens vers les entreprises concernés si justifiés ; pas de multiplication du volume de news par le nombre de tickers. |
| **Qualité / disponibilité** | Jour/heure déclarés, source, statut et historique documentaire possible. | Âge, précision, source, version, disponibilité réelle ; couverture inconnue distincte de l'absence de news. |
| **FinBERT** | URLs et courts extraits déclarés. | Récupérer titre/corps originaux et date prouvée. Ne pas scorer les mécanismes ou paraphrases de l'IA comme s'il s'agissait des articles. |

Les guidances du rapport peuvent aussi désigner des prévisions d'analystes,
objectifs de cours ou scénarios : `guidance_revision` ne signifie pas
automatiquement `management_guidance`. Une surprise nécessite un consensus
archivé **avant** l'annonce et de périmètre comparable, absent de ce simple tri.

## Points bloquants avant import

| Contrôle | Candidats concernés | Traitement |
| --- | ---: | --- |
| Heure avec fuseau déclarés | 3 658 | Horodatages candidats, pas encore vérifiés sur les sources. |
| Jour seul | 3 179 | Pas de minuit fictif ; qualification nécessaire avant utilisation hourly. |
| Heure sans fuseau qualifié | 186 | Retrouver la publication d'origine, ne pas supposer ET. |
| Date absente / plusieurs dates | 17 / 20 | Quarantaine temporelle jusqu'à distinction publication, mise à jour et événement. |
| Jour déclaré hors pilote hourly | 171 | Frontière UTC à résoudre pour les heures proches du cutoff ; aucune admission automatique. |
| Magnitude non scalaire | 1 650 | Ranges, bornes, approximations et unités à structurer ; aucun midpoint inventé. |
| Scalaire brut non littéral dans la courte citation | 1 821 | Revoir citation et conversion d'échelle. Ce ne sont pas nécessairement 1 821 erreurs : 1 milliard et 1 000 millions peuvent être cohérents. |
| Citation avec ellipse | 392 | Retrouver un extrait continu et ses offsets. |
| URL encore manquante | 2 | Deux lignes AEP ; pas de source inventée. |
| Mécanisme économique rédigé dans le rapport | 7 060 | Métadonnée d'analyse/hypothèse, pas fait sourcé ni label de rendement. |

Ces catégories se recouvrent. Le contrôle horaire est syntaxique, pas une
attestation de première publication. Date d'acceptation SEC, horaire prévu de
webcast et clôture d'une opération ne remplacent pas la publication du texte.

Le rapport vise **16/10/2025–16/10/2026 inclus**, alors que notre pilote est
**[14/10/2025 00:00 UTC, 14/10/2026 00:00 UTC)**. Il n'assure donc pas les deux
premiers jours et contient des publications après notre fin de période.
**6 852 candidats** ont un seul jour déclaré situé dans le pilote ; ce filtre
calendaire ne constitue toujours pas leur admission.

## Rapprochement avec les archives existantes

Seulement **18 URLs** correspondent exactement à notre lot PFE déjà archivé :
30 candidats y renvoient, dont **16** ont une citation exactement présente
dans le texte archivé. Une citation présente ne valide pas automatiquement
les entités, le montant, les unités et l'attribution de toute la ligne.

**85 URLs** portent plusieurs jours de publication déclarés dans le rapport.
Cela peut représenter une mise à jour, une page évolutive ou une erreur :
ne pas tout ramener au jour le plus ancien. Un écart avec l'archive existante
concerne BSX/Imager II ; la revue primaire ci-dessous en explique la chronologie.

## Vérifications primaires ponctuelles

Sept sources ouvertes, pas un contrôle exhaustif des 5 469 URLs. Leurs pages
ne deviennent pas automatiquement de nouvelles captures dans le DocumentStore.

| Cas | Résultat utile au tri | Conséquence feature |
| --- | --- | --- |
| NVIDIA / Microsoft / Anthropic | Plafonds d'investissement distincts : jusqu'à 10 Md$ NVIDIA et 5 Md$ Microsoft, pas un engagement commun de 10 Md$. [Microsoft](https://blogs.microsoft.com/blog/2025/11/18/microsoft-nvidia-and-anthropic-announce-strategic-partnerships/). | Attribution par investisseur, plafond et statut prévu ; la citation tronquée ne suffit pas au montant collectif. |
| Micron Q1 FY2026 | Publication du 17/12/2025 à 16:01 EST ; revenu présenté à 13,64 Md$ ; outlook suivant à 18,70 Md$ ± 0,40 Md$. GAAP/non-GAAP distingués par la source. [Micron](https://micron.gcs-web.com/news-releases/news-release-details/micron-technology-inc-reports-results-first-quarter-fiscal-2026). | Bon candidat C après citation complète : actual et guidance séparés, intervalle et période conservés. |
| Duke Energy, Caroline du Nord | Deux demandes tarifaires publiées le 20/11/2025 : 1 Md$ et 729 M$ de hausse annuelle demandée, soumises à approbation. [Duke Energy](https://news.duke-energy.com/releases/duke-energy-proposes-new-investments-in-north-carolina-to-boost-reliability-and-support-economic-growth-across-the-state). | Deux périmètres ; ni recettes déjà réalisées ni décision approuvée. |
| BSX Imager II | Historique FDA : alerte du **28/08/2026**, mise à jour en rappel Class I du **25/09/2026**. L'ancien lot retient le 25/09 via l'index. [FDA](https://www.fda.gov/medical-devices/medical-device-recalls-and-early-alerts/angiographic-catheter-recall-boston-scientific-removes-imager-ii-angiographic-catheters). | Correction documentaire à préparer dans une nouvelle version : ne pas antidater au 28/08 les faits ajoutés en septembre. Aucun changement du lot scellé pendant cet inventaire. |
| NVIDIA / TSMC | La source affiche le **17/10/2025** pour le jalon de fabrication Blackwell aux États-Unis. [NVIDIA](https://blogs.nvidia.com/blog/tsmc-blackwell-manufacturing/). | Date utile ; ne prouve pas un pourcentage de production américaine ni une nouvelle exposition chiffrée. |
| NVIDIA / Hugging Face | Annonce d'accord d'acquisition, le 03/09/2026, à 12 930 300 000 $. [NVIDIA](https://blogs.nvidia.com/blog/nvidia-to-acquire-hugging-face/). | Conserver `announced_plan` tant que clôture non sourcée ; montant et échelle à représenter sans perte. |
| Fed 16/09/2026 | Communiqué à 14:00 EDT, hausse de 25 points de base. [Fed](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260916a.htm). | Événement macro partagé à 18:00 UTC ; pas une news société dupliquée sur tout l'univers. |

## Ordre d'utilisation proposé

1. Requalifier d'abord les documents déjà archivés et l'historique FDA : coût
   réseau limité, corrections auditables, aucun remplacement silencieux.
2. Récupérer les sources primaires de résultats/guidances et de relations
   commerciales. Une capture par document, plusieurs faits si nécessaire.
3. Importer les réponses PFE après revue champ par champ : preuve exacte,
   horloges, alias légaux, devise/échelle/période, actual/forecast, planned/closed.
4. Construire événements, finances et relations GNN en sidecars séparés.
   `available_at` garde réception/extraction/revue réelles ; toute vue historique
   reconstruite reste explicitement rétrospective et non certifiée PIT.
5. FinBERT seulement sur textes originaux récupérés, puis couverture et
   benchmark. Ne pas considérer ce rapport sélectionné comme un flux exhaustif.

La liste ne crée pas à elle seule de consensus historique, embeddings valides,
poids clients/fournisseurs, expositions géographiques ou canaux de sentiment.
L'absence d'une ligne reste **couverture inconnue**, pas événement zéro.

## Reproduire le tri

```powershell
& .\.venv\Scripts\python.exe scripts\pfe\news\triage_news_research.py
& .\.venv\Scripts\python.exe -m pytest tests\pfe\news\test_news_research.py -q
```

Le script ne télécharge rien et ne modifie pas le rapport brut. Sa destination
dépend des empreintes de l'entrée, du code et des données de référence. Reprise
par manifest ; pas d'écrasement d'une destination incompatible.
**14 tests du tri passent** ; avec les tests news existants sous Python 3.10 :
30 passent, trois tests PFE nécessitant son environnement isolé sont sautés.
Dans l'environnement PFE isolé, **33/33 passent**, sans tests sautés.
