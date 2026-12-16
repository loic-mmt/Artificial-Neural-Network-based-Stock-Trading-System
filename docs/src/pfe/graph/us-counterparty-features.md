# Contreparties cotées : OHLCV internationaux et entrées GNN

Extension du 16 octobre 2026, séparée des [142 actions tradées](../ohlcv/us-hourly-pfe-features.md)
et du [graphe économique v6](us-economic-gnn-research-v6.md). Même année :
**14 octobre 2025 inclus → 14 octobre 2026 exclu**. Les nouvelles entreprises
servent de contexte ; elles ne deviennent pas automatiquement des actifs tradés.

## Inventaire et collecte

L'inventaire part des **157 entreprises externes déjà nommées**, puis distingue
deux parents supplémentaires : Seven & i et ASE Technology Holding. Ni recherche
récursive illimitée ni sélection selon les performances financières.

| Élément | Résultat |
| --- | ---: |
| Entreprises inventoriées, parents distincts compris | 159 |
| Cotations qualifiées dans la période, radiations ultérieures comprises | 89 |
| Contreparties avec OHLCV et features | 87 |
| Source LSE / complément public Yahoo 60m | 62 / 25 |
| Lignes dans l'année cible | 222 817 |
| Cotations sans historique obtenu | SPR, NSA |
| Entreprises sans instrument indépendant renseigné | 70 |
| Taille réelle des 87 Parquets de features | 2 015 637 858 octets, soit 1,88 Gio |

Les 70 ne sont **pas toutes certifiées non cotées** : 29 ont une preuve de
participation/JV sans cotation indépendante qualifiée ; 29 restent à qualifier ;
trois sont radiées avant le pilote, deux devenues privées avant le pilote, deux
sont des filiales distinctes du parent coté. S'ajoutent Cargill privé confirmé,
FICC filiale, Henkel Adhesive Technologies division, ALPLA entreprise familiale
sans instrument qualifié, et City Therapeutics en projet de cotation. Une
participation minoritaire ne prouve pas à elle seule la non-cotation.

Collecte de bougies LSE : **138 requêtes, 26 311 612 octets**, qualification
initiale partagée comprise ; **aucun export bulk**. Complément public :
**27 tentatives, 5 299 372 octets**. Les deux refus SPR/NSA ne sont pas contournés.
Découverte des profils et vérifications web séparées de ces compteurs.
SpaceX, qualifié ensuite, ajoute **deux requêtes LSE et 161 013 octets** dans un
complément immuable : total des collectes ciblées **140 requêtes / 26 472 625 octets**.

Le catalogue LSE est un snapshot local vérifié, pas une découverte actuelle
exhaustive. `company_profiles` atteint **5 000 entrées** : réponse explicitement
partielle. L'absence d'un titre ne prouve pas sa non-cotation ; présence au
catalogue ne garantit pas des bougies.

### Cotations étrangères retenues

| Place / devise | Instruments |
| --- | --- |
| Corée / KRW | Samsung `005930.KS`, SK hynix `000660.KS` |
| Taïwan / TWD | TSMC `2330.TW`, UMC `2303.TW`, holding ASE `3711.TW` |
| Japon / JPY | Advantest `6857.T`, SCREEN `7735.T`, Kioxia `285A.T`, Fuji Oil `2607.T`, Nippon Shokubai `4114.T`, Japan Tobacco `2914.T`, Mitsubishi Materials `5711.T`, FANUC `6954.T`, Seven & i `3382.T` |
| Hong Kong / HKD | Xiaomi `1810.HK`, SMIC `0981.HK`, Fosun Pharma `2196.HK` |
| France / EUR | Airbus `AIR.PA`, Danone `BN.PA`, Safran `SAF.PA` |
| Pays-Bas / EUR | Besi `BESI.AS` |
| Belgique / EUR | UCB `UCB.BR`, Shurgard `SHUR.BR` |
| Allemagne / EUR | Siemens `SIE.DE`, pas Siemens Energy |
| Espagne / EUR | Telefónica `TEF.MC` |
| Suisse / CHF | ABB `ABBN.SW`, Nestlé `NESN.SW` |
| Suède / SEK | AAK `AAK.ST` |
| Londres / GBp | AstraZeneca `AZN.L`, Senior `SNR.L` ; pence, pas livres |
| Singapour / SGD | Wilmar `F34.SI`, ST Engineering `S63.SI` |
| Inde / INR | Manorama `MANORAMA.NS` |

Les autres utilisent leur instrument US sélectionné. Les
[identités, preuves, calendriers, devises et ratios ADR](../../../../configs/data/active/us_counterparty_securities_v1.json)
sont conservés. Les [rectifications holding/filiale et de représentation](../../../../configs/data/active/us_counterparty_relations_v1.json)
forment un delta ; l'inventaire ayant servi à la collecte reste immuable.

### Identités et dates sensibles

| Cas | Traitement |
| --- | --- |
| ASE | `3711.TW` appartient à la holding, pas à Advanced Semiconductor Engineering. Deux nœuds, pas de copie de prix. La [filiale](https://ase.aseglobal.com/about-ase/corporate-governance/) confirme leur distinction. |
| 7-Eleven | Distinct de Seven & i `3382.T`. Le [projet d'IPO de mars 2025](https://www.7andi.com/library/dbps_data/_material_/localhost/en/release_pdf/2025_0306_ir01en.pdf) n'est pas une cotation réalisée ; aucun cours du parent affecté à SEI. |
| Fiserv | `FI` → `FISV` au 11/11/2025, même CUSIP. L'[instruction Nasdaq](https://www.nasdaqtrader.com/TraderNews.aspx?id=DTN2025-32) demande explicitement la conservation de l'historique FI sous FISV. |
| HONA | [Début de négociation le 29/06/2026](https://www.honeywell.com/us/en/news/press-releases/2026/06/honeywell-aerospace-completes-spin-off-from-honeywell-technologies-and-begins-trading-on-nasdaq). Aucun cours avant la scission. |
| MDLN / GENB | À partir du 17/12/2025 / 27/02/2026, premières négociations qualifiées, pas depuis la création juridique. |
| SpaceX | `SPCX`/Nasdaq, CIK 1181412, première négociation le 12/06/2026 selon [l'émetteur](https://ir.spacex.com/updates/releases-details/2026/Space-Exploration-Technologies-Corp--Announces-Pricing-of-Initial-Public-Offering/default.aspx), corroborée par le registre SEC et les bougies reçues. **Pas privée sur toute l'année** ; 1 302 lignes après IPO, conservées dans le complément. |
| SPR / NSA | Fenêtres arrêtées aux radiations dans le pilote. Aucun remplacement par Boeing/Public Storage. Aucune bougie admissible reçue. |
| TotalEnergies | [ADR → action ordinaire US le 08/12/2025, 1 pour 1](https://totalenergies.com/investors/shares-and-dividends/totalenergies-shares/totalenergies-shares-listed-on-the-nyse). Série USD conservée, sans collage des cours EUR. |
| Unilever | ADS/ordinaire 1:1 dans le [rapport FY2025](https://www.unilever.com/files/esef-nl-2025.html). Scission et consolidation 8 pour 9 dans la période ; ajustement fournisseur inconnu, pas de total return certifié. |
| Philips | PHG/NYSE et ISIN vérifiés chez l'émetteur ; représentation NY Registry conservée. Un flag ADR fournisseur ne suffit pas à inventer un ratio. |
| Cargill / Henkel Adhesives | [Cargill](https://www.cargill.com/about/financial/credit-financial-information) se dit privé ; [Henkel](https://www.henkel.com/our-businesses) décrit une division. Pas de faux ticker pour ces nœuds. |

Les ratios sourcés restent des métadonnées : aucune conversion automatique de
cours, volumes, capitalisations ou comptes IFRS/US GAAP. Les dates d'IPO
génériques du profil LSE ne sont pas utilisées comme preuves.

## Features et estimation préalable

**1 844 colonnes numériques par contrepartie** : 1 797 du moteur PFE OHLCV,
43 de calendrier local et quatre diagnostics : calendrier, PIT, unité de
cotation, ajustement. Fenêtres **5/20/60**, chauffe sur au plus 512 observations
antérieures. Seule l'année cible est exportée.

Estimation avant calcul : **3 267 789 280 octets** en matrice dense float64,
**1 633 894 640** en float32 et **1 930 144 261** de Parquet projetés, soit
environ **1,80 Gio**, selon la compression du pilote original. Projection,
pas garantie de compression.
Ce premier calcul porte sur 86 séries. Le complément SpaceX dispose de sa
propre estimation préalable ; les **87 séries** représentent finalement
**3 286 996 384 octets** en dense float64 ou **1 643 498 192** en float32.
Taille réelle Parquet : **1,88 Gio**, hors profils et tables de graphe.

Les **107 features de prix par séance** sont omises : aucune séance US imposée
au Japon, aucune pause déjeuner reconstruite depuis de fausses minutes.
Horaires, jours fériés et DST utilisent les calendriers locaux lorsqu'ils sont
disponibles. Trois séries n'ont pas de planning annuel PFE exploitable :
**MANORAMA.NS, F34.SI, S63.SI**. Colonnes dépendantes manquantes et masque
explicite, pas de calendrier d'une autre place substitué. Fuseaux/horaires
officiels conservés dans les métadonnées. Enchères/extensions non certifiées.

Des bars japonais reprennent à `xx:30` après déjeuner : horodatages réels
conservés. L'adaptateur utilise les noyaux observés du **PFE épinglé**, avec
parité testée contre l'API publique sur grille régulière. Pas de rééchantillonnage
H1 en minutes. Clôture structurelle prudente : **ouverture + 1 h**, y compris
pour les derniers bars tronqués d'une séance.

NaN de chauffe ou de données absentes conservés. Infinis nettoyés comme dans
l'API publique PFE. Profils annuels pour inventaire seulement ; sélection
des constantes/doublons/corrélations **sur TRAIN**, avant un futur benchmark.

## Graphe et sociétés sans série propre

Delta : **10 assertions, huit sources et quatre mesures d'équité** : Seven & i/SEI,
holding ASE/ASE/SPIL, Airbus/Satair, Darling et Valero/DGD, Barrick et Newmont/NGM,
Nestlé/CPW. Preuves non datées → réception seulement, sans rétrodatation à l'année
citée dans une page historique. Pourcentage d'équité ≠ poids de message.

Le lecteur [counterparty_graph.py](../../../../src/trading_system/data/counterparty_graph.py)
combine relations temporelles et prix sur des **nœuds d'entreprise**. Alphabet
n'est pas doublé par GOOG/GOOGL. Une seule cotation sélectionnée par entreprise,
pas de doublon ordinaire/ADR.

À chaque décision : relations déjà publiées dans la vue exploratoire, puis
dernier bar du voisin **clôturé avant ou à la décision**. Prix vieux de plus de
**96 heures**, antérieurs à l'IPO ou postérieurs à la radiation → NaN. Masques
séparés : observation, fraîcheur, même heure, âge ; masque par cellule aussi.
Une clôture asiatique peut ainsi contextualiser la séance US sans synchronisation
fictive des places.

Filiales, JV et privées restent dans les relations avec preuves/types/mesures.
Sans série propre : prix absent, aucun zéro économique ni prix du parent.
Pas de moyenne de niveaux KRW/USD/GBp. Le lecteur charge les seules colonnes
demandées et garde ce sous-ensemble en mémoire, sans relire tous les Parquets
à chaque pas.

```python
from trading_system.data.counterparty_graph import CounterpartyStore

store = CounterpartyStore(
    "data/derived/pfe-counterparties/20251014-20261014-v1/graph",
    columns=("returns.simple", "returns.simple_w5", "candles.range_relative"),
    allow_non_pit=True,
)
snapshot = store.snapshot("2026-07-15T20:00:00Z")
```

**Exploratoire, pas historique PIT certifié** : identités/sources reçues maintenant,
révisions de cours possibles, ajustements inconnus. Chargement protégé par
`allow_non_pit=True`. La vue stricte ne transforme pas les preuves reçues en
octobre 2026 en informations disponibles historiquement. Les anciens
entraînements ne consomment pas automatiquement ces nouveaux nœuds.

## Sorties et reprise

Captures : `data/external/pfe-counterparties/20251014-20261014-v1/`.
Production : `data/derived/pfe-counterparties/20251014-20261014-v1/`.

| Sous-dossier/fichier | Contenu |
| --- | --- |
| `inventory/` | Inventaire initial immuable utilisé par LSE |
| `inventory_final/` | Ajout GENB sans réécriture du premier inventaire |
| `price_sources.json` | Premier lot de 86 séries ; deux indisponibles ; index immuable |
| `feature_size_estimate.json` | Estimation avant génération |
| `prices/ohlcv/` | 86 Parquets, profils, reçus, inventaire agrégé |
| `supplement/` | SpaceX : capture LSE séparée et 87e jeu de features ; fusion logique dans le graphe |
| `graph/` | Faits, sources, mesures, entreprises, instruments, registre et manifeste |
| `audit/` | Couverture prix, entreprises sans prix, contrôles et snapshots réels |

Depuis PowerShell, avec l'environnement PFE déjà initialisé :

```powershell
.\.cache\pfe-hourly-venv\Scripts\python.exe -u scripts\pfe\graph\run_us_counterparty_features.py --stage all --resume
```

Étapes : `qualify`, `inventory`, `collect`, `public-fallback`, `features`, `supplement`, `graph`,
`audit`. Ce coordinateur vérifie et réutilise les étapes scellées **sans nouvelle
collecte ni recalcul**. Entrée/code changé → refus, nouvelle version requise.
Ne pas rappeler les collecteurs internes pour remplacer un rapport déjà consommé.

## Audit réel

Les **87 séries** passent les contrôles d'empreintes, clés, nombres finis,
grilles source et dates de cotation. Les **854 faits v6** et les six scripts
gelés sont inchangés. Graphe final : **864 faits, 157 mesures, 583 entités**,
avec 228 entreprises disposant d'un registre de features, dont 141 émetteurs
tradés et 87 contreparties. Les données ne créent pas toutes des nœuds actifs
à chaque date : leur admission dépend des relations documentées disponibles.

| Décision UTC | Nœuds admis | Arêtes typées | Nœuds avec prix frais |
| --- | ---: | ---: | ---: |
| 14/10/2025 20:00 | 223 | 153 | 180 |
| 15/01/2026 20:00 | 237 | 184 | 190 |
| 15/04/2026 20:00 | 266 | 234 | 202 |
| 15/07/2026 20:00 | 271 | 236 | 207 |
| 13/10/2026 20:00 | 268 | 232 | 200 |

Ces snapshots passent l'invariance des préfixes : retirer les futurs prix ou
faits ne change pas l'état antérieur. En strict historique : **zéro arête**,
puisque les preuves ont été reçues maintenant. Les 87 fichiers contiennent
**7 895 678 NaN sur 410 874 548 cellules**, soit environ **1,92 %** ; cela ne
mesure ni l'exhaustivité des séances ni la couverture économique totale.
Le scan de **627 artefacts** n'a trouvé aucune occurrence des identifiants
API/contact locaux. Reprise terminée vérifiée sans recalcul ni nouvelle requête.
**173 tests passent**, dont 22 propres à cette extension ; le lecteur passe
aussi ses 13 tests sous Python 3.10. Les avertissements restants proviennent
des anciennes concaténations/pct_change pandas, sans correction hors périmètre.

## Ce qui reste

SPR/NSA : source historique autorisée couvrant la période avant radiation.
Les **29 identités non qualifiées** figurent dans `audit/unpriced_companies.parquet` :
STATS ChipPAC, Orna, SystImmune, OCC, The Nuclear Company, Etraveli, Headspace,
Vori, HOPCo, TailorCare, OpenAI, Hess Guyana, CNOOC Guyana, British Airways,
Alianza Team Foods, Intercontinental Specialty Fats, CMR Surgical, Gulsan,
Optima Packaging, Anthropic, Yahoo, AJA, Cologix, Utimaco, Carta, SKIMS,
Frye, Rutherford et Inovision. Plusieurs sont des filiales connues ou financées
en privé ; cela ne qualifie pas automatiquement un instrument, une classe
d'actions ou une chronologie historique.

Cette extension ne fournit **pas les 2 999 features pour chaque entreprise** :
nouveaux fondamentaux SEC/IFRS, news, options, IV/OI, intrabar minute, poids
confidentiels et historique exhaustif des relations restent à collecter/qualifier.
Les macros communes déjà produites ne sont pas retéléchargées. Ajustements,
identités, délais de diffusion et droits de redistribution restent à certifier
avant une utilisation autre que cette recherche locale. Aucun entraînement.
