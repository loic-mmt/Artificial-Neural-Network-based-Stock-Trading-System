# Compléments PFE : inventaire et production annuelle US

Je complète le [pilote OHLCV](ohlcv/us-hourly-pfe-features.md), les
[premiers compléments](context/us-hourly-pfe-additional-features.md) et les
[preuves GNN v6](graph/us-economic-gnn-research-v6.md). Même périmètre :
**142 actions**, du **14 octobre 2025 inclus au 14 octobre 2026 exclu**,
soit **525 136 observations hourly**. Les contextes communs utilisent
l'union des **4 031 clôtures structurelles**.

Cette étape prépare des candidats, leur provenance et leurs profils ; elle
ne sélectionne pas les features, ne crée aucun label et ne lance aucun
entraînement. Les anciens Parquets, le checkout PFE et les six scripts
gelés OHLCV/options/contexte restent inchangés.

## État de production du 16 octobre 2026

Racine des nouveaux sidecars :
`data/derived/pfe-us-hourly/completion-20251014-20261014-v2/`.

| Bloc | Colonnes numériques stockées | Portée | État |
| --- | ---: | --- | --- |
| Compléments macro locaux | 30 | Contexte commun | Terminé ; révisions, moments, pentes et spread/ratio DGS10–DGS2. |
| Références locales | 238 | Contexte commun | Terminé ; treize ETF et VIX, niveaux, rendements et fenêtres 5/20/60. |
| Qualité daily | 14 | 142 sidecars | Terminé ; 525 136 lignes, deux colonnes restent entièrement inconnues. |
| FX et énergie FRED/ALFRED | 190 | Contexte commun | Terminé ; cinq séries, transforms macro et références. Six moments w60 restent NaN. |
| État politique US | 30 | Contexte commun | Terminé ; président, House, Senate et gouvernement unifié/divisé. Vue rétrospective explicite. |
| Compléments GNN | 172 | 142 sidecars | Terminé ; 525 136 lignes, 106 états, 12 colonnes entièrement NaN. |
| PageRank convergé | 5 | 142 sidecars | Terminé ; calcul PFE séparé, plafond 1 000 itérations. |
| Fondamentaux SEC | 188, dont 94 masques | 142 sidecars, 141 émetteurs | Terminé ; 525 136 lignes, 70,39 Mio, dix canaux de dette totale restent NaN. |
| Intrabar et séance minute | 300, dont trois masques | 142 cibles | Collecte minute et calcul automatique en cours ; 287 intrabar, huit séance et deux diagnostics H1. |

Les nombres incluent ici les masques et diagnostics. **Ils ne sont pas un
pourcentage des 2 999 colonnes du catalogue** : les configurations,
références, périodes comptables, interactions et conventions de comptage
diffèrent. Une formule implémentée peut aussi rester NaN faute de donnée
admissible. Les contextes communs ne sont pas recopiés 142 fois sur disque.

Les huit blocs terminés représentent **131,86 Mio de Parquets de
features**, hors états intermédiaires, profils, captures et intrabar.
L'état exact des travaux longs est dans `completion_inventory.json` et les
rapports de chaque bloc ; les valeurs d'un inventaire intermédiaire ne
doivent pas être interprétées comme une collecte annuelle terminée.

## Ce qui était disponible immédiatement

| Famille du catalogue demandé | Données et implémentation disponibles | Limites restantes |
| --- | --- | --- |
| Prix/rendements/bougies, statistiques, volatilité, tendance, volume, niveaux, séquences | Pilote OHLCV déjà produit ; les familles comptent respectivement 44, 510, 47, 58, 48, 45 et 39 colonnes. | Liquidité estimée depuis OHLCV, pas carnet d'ordres observé. |
| Technique, chandeliers, complexité, structure | 391, 305, 261 et 49 colonnes dans le pilote. | Neuf Hurst/FFT w5 restent non calculables avec les définitions choisies. |
| Calendrier et sessions | Base hourly, sidecar XNYS, jours/semaine/mois et cycle électoral déjà calculés. | Les douze anciens trous calendrier ont des équivalents XNYS ; ne pas les compter comme douze informations nouvelles. Séance fine traitée après collecte minute. |
| OLS/Ridge walk-forward | 22 sorties déjà produites ; trois prédicteurs, horizon cinq observations, erreurs uniquement après maturité. | Aucune performance prédictive revendiquée. |
| Macro | Sept séries ALFRED locales et VIX ; 30 compléments ajoutés. | Le calendrier d'annonces, le consensus avant publication et les surprises ne se déduisent pas des niveaux macro. |
| Références et contexte marché | Performance relative, bêta et corrélations ETF déjà disponibles ; 238 compléments ajoutés. | Horloges daily reconstruites ; ni FX ni exposition économique ne sont déduits d'un simple ticker. |
| Cross-section | 42 sorties univers, plus sidecar secteurs/industries et masques. | Classification actuelle, non historique certifié ; univers observé, pas marché US complet. |
| Transformations ciblées | 44 colonnes OHLCV et 36 transformations options prévues par le suiveur existant. | Couverture options encore liée aux archives effectivement reçues. |
| Qualité daily | 14 sorties ajoutées depuis les daily locaux, avec expiration après quatre jours. | `session_complete` et `receipt_age_seconds` restent inconnus. Ajustements prix/volume non certifiés. |
| Graphes : nœuds, paires, arêtes et dynamique | Compléments décrits ci-dessous depuis les preuves v6 locales. | Poids manquants, identités historiques et disponibilité historique ne sont pas inventés. |

## Collectes réalisables et effectivement exécutées

Captures publiques :
`data/external/pfe-completion/one-year-20251014-20261014-v2/`.
Les réponses, reçus réels, empreintes, paramètres et sorties normalisées
sont conservés. Les captures initiales compatibles ont été réutilisées,
sans redemander les mêmes données.

| Source | Collecte et utilisation | Qualification |
| --- | --- | --- |
| FRED/ALFRED | DEXUSEU, DEXJPUS, DEXTAUS, DCOILWTICO et DHHNGSP téléchargées ; 190 colonnes produites. | EUR/USD, USD/JPY et USD/TWD avec unités explicites. WTI/Henry Hub sont des prix spot, pas des futures négociables. Pas d'exposition entreprise déduite. |
| Politique US | Deux pages officielles House capturées ; ligne du 119e Congrès vérifiée pour les trois branches retenues. | Histoire reconstruite des dates d'entrée en fonction, pas archive de publications PIT. La page Senate a répondu 403 ; la source House suffit pour cet état. |
| SEC EDGAR | Registre officiel, submissions et Company Facts des 141 CIK, correspondant aux 142 classes de titres. | Contact fourni via `SEC_USER_AGENT`, jamais inscrit dans les recettes ou journaux. Mapping courant des identités uniquement. |
| CFTC COT | 276 observations normalisées pour les trois métriques du contrat e-mini S&P 500, marché 13874A. | Features PFE calculées à réception actuelle ; **pas utilisables sur l'année historique** sans calendrier de publications vérifié. |
| International TSMC | Tables officielles 2024, 2025, 2026 ; 24, 24 et 18 observations normalisées. | Revenus et croissance rapportée, pas un historique d'anciennes versions des pages. Features à réception uniquement. |
| UCDP | CSV Candidate 2025 et versions mensuelles janvier–août 2026 ; 27 540 enregistrements sélectionnés après résolution des versions fournisseur. | Arrêt de couverture au 31 août ; réception actuelle conservée, pas de backdating à la date d'un conflit. |
| LSE corporate actions | Deux pages REST par ticker : **142 captures**, **504 lignes normalisées**, **23 lignes en quarantaine**. | 285 requêtes avec contrôle quota, 138 910 octets de réponses ; aucun export bulk. Pas de rendements ajustés fabriqués. |
| LSE minute | Collecteur borné sur l'année, plus sept jours de chauffe ; création intrabar automatique après chaque ticker. | En cours, reprise et contrôle du H1 figé. Aucun export bulk. |
| GDELT | Tentative bornée sur sept jours, rejetée HTTP 429. | Pas de boucle de retries ; ni features annuelles ni couverture news complète revendiquées. |

### Fondamentaux SEC : conserver les révisions

La première normalisation avait rejeté cinq émetteurs : des faits anciens
hors périmètre rendaient certains lots ambigus ou non numériques. Je
conserve cette capture initiale et prépare une vue séparée, **sans nouveau
GET** : sélection des dépôts 10-K/10-Q et amendements 2023–13 octobre 2026
avant normalisation, puis traitement des concepts par PFE. Les **141 CIK
passent**, sans concept restant en quarantaine.

Le mode natif « réception » choisit légitimement la déclaration la plus
récente apprise dans un lot. Il ne convient pas, seul, à la reconstruction
des anciennes versions. `sec_vintages/` conserve donc les versions connues
par acceptation, avec **réception réelle séparée**, `published_at` inconnu
si non démontré et `point_in_time=False`.

Le sidecar `sec_sparse_v2/publication_proxy/` calcule 47 valeurs et 47
masques pour chacun des modes **quarter/annual** : **188 colonnes**. Il
utilise explicitement une hypothèse exploratoire `publication/acceptance
+ 1 jour`, sans la présenter comme heure réelle de diffusion. Les périodes,
unités, contextes, devises et ambiguïtés restent gérés par PFE. Il ne
remplit pas des fondamentaux actuels sur toute l'histoire.

Le calcul est effectué aux dépôts, changements de période et expirations
de 550 jours, puis aligné en arrière. Les âges continuent d'avancer entre
deux états ; les masques et expirations ne sont pas figés. Les états sont
mis en cache par CIK, ce qui évite de recalculer les mêmes déclarations à
chaque heure et pour GOOG/GOOGL. Vérification réelle AAPL/GOOG : parité avec
PFE direct sur quatre décisions et les deux modes comptables.

La production finale utilise **4 170 états quarter/annual**, puis diffuse
les valeurs sur les heures admissibles. Les dix colonnes entièrement
NaN sont `debt`, `debt_to_assets`, `debt_to_equity`, `net_debt` et
`debt_age_seconds`, pour les deux périodes : le mapping SEC PFE ne
qualifie pas de dette totale. **La dette long terme disponible n'est pas
renommée dette totale**, et plusieurs composantes susceptibles de se
recouvrir ne sont pas additionnées arbitrairement.

### Intrabar : qualifier avant d'enrichir

Les probes LSE ont validé les pages `1m`, 5 000 lignes maximum, dataset
`stocks`, dates UTC au format attendu par l'API. Le pilote AAPL contient
234 456 minutes, chauffe comprise, et produit **3 954 × 300** valeurs.

Le moteur natif PFE utilise cinq segments, dix bins, échelles 1/5/10.
Les chemins minute ne sont admis que si leur OHLCV agrégé correspond au
**H1 source inchangé**, avec `rtol=1e-6`, `atol=1e-8`. Sur AAPL, **108
heures sur 3 954** divergent : les mesures dépendantes sont masquées,
les diagnostics et données sources restent conservés. Aucune correction
silencieuse des prix H1 ni invention de minutes absentes.

Les huit mesures de séance exigent la minute finale exacte de l'heure.
Avant l'ouverture 09:30 NY et avant la fin de l'opening range 09:45, les
mesures concernées restent manquantes. Pas de propagation de la dernière
minute sur une clôture non observée. Sur AAPL, 1 661 heures ont des valeurs
de séance admissibles ; les gaps nuit et week-end ont leur propre masque.

Budget persistant : **6 Gio de trafic**, 15 000 requêtes, 90 appels/minute,
512 Mio de réserve de quota fournisseur et 16 Gio d'espace libre minimum.
L'estimation initiale prudente était de 3,55 Gio de trafic et 1,17 Gio pour
une matrice intrabar float64 complète des 142 actions ; ce n'est pas une
taille Parquet mesurée. Aucun des quotas d'exports bulk des options n'est
consommé par ce collecteur REST.

Un verrou fichier Windows a interrompu la première extension après 29
tickers. La reprise conserve pages, curseurs, reçus et budget ; le
superviseur tente au plus cinq reprises sur `WinError 5/32`, pas sur une
erreur de données, un HTTP 403 ou un quota épuisé.

### GNN : ce qui est transporté, ce qui ne l'est pas

Le [builder](../../../scripts/pfe/graph/build_us_pfe_graph_completion.py) produit
centralités dirigées, dépendances, exposition documentée, deux sauts,
canaux voisins et dynamique documentaire. Les deux métriques horaires
sont `returns.open_close` et `candles.range_relative` ; canaux tous
voisins, fournisseurs, clients et concurrents. Les prix des contreparties
externes inconnues restent absents, avec couverture explicite.

Le réseau reste celui des preuves **disponibles selon publication_proxy à
chaque état**. Les états futurs ne choisissent pas les paires d'un état
passé. Les identités GOOG/GOOGL partagent un émetteur : le représentant
canonique utilisé pour les voisins est enregistré, sans double comptage.
Gouvernements et produits sont des contextes dans la projection PFE,
jamais renommés entreprises ou fournisseurs physiques.

Les sorties longues comprennent **25 229 lignes de paires** et **22 060
lignes d'attributs d'arêtes**. Une borne `valid_until` empêche de prolonger
une paire ou une arête après son état. Les huit attributs numériques sont :
parts de revenu et d'approvisionnement, exposition exacte/bornes,
âge publication-proxy, âge réception et indicateur PIT, avec masques
séparés. Les preuves, unités et dénominateurs complets restent dans v6.

Une fraction n'est transportée comme poids que si elle est exacte,
unique et de contexte compatible. Une borne, une concentration anonyme
ou une dépendance qualitative ne devient pas une pondération artificielle.
L'expiration documentaire n'est pas une rupture réelle de contrat ; les
changements de poids sont des observations nouvellement documentées.

Le PageRank natif plafonné à 100 itérations n'avait pas convergé. Le
supplément [PageRank](../../../scripts/pfe/graph/build_us_pfe_pagerank.py) utilise la
même méthode PFE avec plafond explicite de **1 000**, tolérance `1e-10`,
damping `0.85`, et refuse une non-convergence. Il ne remplace pas l'ancien
NaN par zéro et ne modifie pas le graphe initial. Le graphe observé n'est
pas un inventaire exhaustif de l'économie.

## Inventaire restant : blocage et moyen de le lever

| Features ou données restantes | Pourquoi non produites ou non utilisables historiquement | Ce qu'il faut obtenir |
| --- | --- | --- |
| Finances extraites du texte, 162 colonnes de la configuration indicative | Une déclaration Apple extraite et citée dans le [lot news](news/us-pfe-news.md), pas six métriques × trois types sur l'univers. Les dépôts structurés SEC ne remplacent pas ce corpus textuel. | Corpus daté complet, unités/périodes, diversité actual/guidance/estimate et revue indépendante. |
| News, événements structurés, sentiment et GDELT annuels | [Premier lot primaire](news/us-pfe-news.md) : 44 documents, 47 faits PFE, 43 événements ; seulement 45/142 titres associés, couverture inconnue. FNSPID ne couvre pas 2025–2026 ; GDELT récent reste insuffisant. | Corpus annuel systématique, publication/réception, heures manquantes qualifiées, couverture et revue indépendante avant benchmark. |
| Consensus, révisions analystes, guidance et surprises | Aucun export historique licencié avec observations connues avant annonce. Les valeurs macro ou résultats après annonce ne remplacent pas un consensus ex ante. | Source/export autorisé, millésimes, publication et références comparables. |
| Options : chaîne historique, IV, Greeks, OI, bid-ask et flux qualifiés | Les archives H1 options fournissent des prix/volumes de contrats négociés. Une chaîne actuelle ne reconstruit pas ces états passés. Sens acheteur/vendeur et positions de dealers inconnus. | Snapshots historiques avec horodatage, conditions d'options ajustées, deliverables et champs réellement fournis. Collecte prix/volume existante non modifiée. |
| Corporate actions et total return | Convention OHLCV `raw`/`split_adjusted` et base du cash par action inconnues. 23 dividendes ont `currency=null` dans le fournisseur. | Confirmation du schéma d'ajustement et des bases par action, devises manquantes, couverture et annonces/publi historiques. |
| COT historique sur l'année pilote | Date du mardi économique ≠ publication ; calendrier hebdomadaire théorique insuffisant, notamment lors des interruptions administratives. | Horaires réellement publiés par rapport/version, pas un vendredi inventé. |
| International TSMC historique | Tables actuelles révisables, sans preuve de publication de chaque valeur/version au moment historique. | Archives des communiqués mensuels et de leurs corrections ; la réception actuelle reste conservée. |
| UCDP historique et septembre–octobre 2026 | Corpus public obtenu arrêté à août ; dates d'événements non assimilables aux publications. Complétude mondiale non certifiée. | Releases suivantes et dates de publication vérifiées ; masques de couverture, pas des zéros signifiant « pas de conflit ». |
| Poids GNN, expositions FX/énergie et comparabilité sectorielle historique | Partenariat ≠ part de revenus ni exposition nette ; beaucoup de poids confidentiels, périmètres et dates restent inconnus. Classification actuelle non historique certifié. | Mesures sourcées et comparables, rôles, unités/dénominateurs, dates effectives, archives d'identité/classification. |
| Valeurs inconnues des blocs déjà calculés | Deux qualités daily inconnues ; six moments énergie w60 exigent 60 observations admissibles sans trous ; certains poids GNN manquent. Dix canaux SEC de dette totale ne sont pas qualifiés par le mapping. Neuf Hurst/FFT w5 insuffisants. | Sources adaptées, mapping de dette totale revu sans double comptage, ou définition de variante explicitement différente. Pas d'imputation arbitraire pour faire disparaître les NaN. |

Les 23 dividendes sans devise concernent **AMT, APD, AXP, BMY, CMCSA,
CSCO, DE, DHR, GD, GE, JPM, MDT, MRVL, NUE, O, ORCL, OXY, SRE, SYK, T,
TMO, USB et VZ**. Les autres lignes de ces tickers sont conservées ; une
ligne douteuse ne fait plus perdre tout le ticker. Devise USD probable
ne signifie pas devise démontrée pour cette ligne.

## Fichiers, horloges et lecture

| Emplacement relatif | Contenu |
| --- | --- |
| `local/{macro,references,daily}/` | Features, profils, reçus et inventaires par bloc. |
| `public/{market,politics}/` | Contextes communs alignés sur les clôtures du pilote. |
| `public/prospective/` | COT, TSMC et UCDP calculés à réception, pas injectés dans le passé. |
| `graphs/` | Features, états structurels, paires, attributs, événements documentaires et caches. |
| `pagerank/publication_proxy/` | PageRank convergé, diagnostics et masques. |
| `sec_sparse_v2/publication_proxy/` | Fondamentaux quarter/annual numériques uniquement ; caches CIK séparés. |
| `intrabar/publication_proxy/` | Features des tickers effectivement terminés ; état partiel tant que 142 non atteints. |
| `completion_feature_catalog.parquet` | Profils réunis des nouveaux blocs : nom, famille, couverture, variance, constante/NaN, scope et bloc. |
| `completion_inventory.json`, `validation.json` | Inventaire observé et audit séparé des reçus terminés. |

Les répertoires préliminaires v1, `sec_sparse/` et la première tentative
`actions/` restent des états de mise au point conservés, **pas les entrées
à utiliser**. Les corporate actions finales sont dans
`data/external/pfe-completion/one-year-20251014-20261014-v2/actions_prepared/` ;
les millésimes SEC préparés dans `sec_vintages/`. Les minutes sont dans
`data/external/lse/us-minute-20251014-20261014-v1/`.

Les trois clés sont `timestamp` (ouverture), `ticker`,
`structural_bar_close=timestamp+1h`. Les valeurs sont calculées au close
structurel, pas au début de cette même bougie. Une stratégie entrant à
l'open doit donc choisir une observation antérieure.

**Aucun bloc ajouté n'est certifié historique point-in-time.** Selon la
source : vintage/date économique avec délai reconstruit, histoire
politique rétrospective, acceptation SEC + un jour, graphe documentaire
publication-proxy ou OHLCV supposé reçu au close. Les reçus réels ne sont
jamais réécrits pour prétendre à une réception ancienne.

Le [lecteur](../../../src/trading_system/data/pfe_completion.py), compatible
Python 3.10 sans importer PFE, exige `allow_non_pit=True`. Il vérifie les
empreintes et horloges, refuse les collisions de noms et joint les blocs
sur les clés exactes ; **aucun forward-fill implicite**. Il n'active
aucune de ces features automatiquement dans un benchmark existant.

```python
from trading_system.data.pfe_completion import join_completion_features

# base = les clés d'un seul ticker, aux dates autorisées pour la décision.
enriched = join_completion_features(
    base, "data/derived/pfe-us-hourly/completion-20251014-20261014-v2",
    "AAPL", blocks=["local/macro", "graphs", "pagerank", "sec"],
    allow_non_pit=True,  # exploration seulement ; pas certification historique
)
```

## Suivi, reprise et contrôles

Ne pas lancer un second writer sur un bloc actif. Les commandes suivantes
s'exécutent à la racine du dépôt, dans le runtime PFE isolé, pas dans le
venv d'entraînement Python 3.10 :

```powershell
$p = ".\.cache\pfe-hourly-venv\Scripts\python.exe"
& $p scripts\pfe\run_us_pfe_completion.py --stage inventory
& $p scripts\pfe\validate_us_pfe_completion.py
```

L'inventaire ne télécharge rien et ne recalcule aucune feature. Les
reprises publiques/corporate vérifient les reçus sans recréer les sorties
à réception actuelle ni refaire des requêtes. Les sorties enregistrées
refusent une recette, un code ou une source modifiés : nouvelle version
de destination nécessaire, pas écrasement silencieux.

Après arrêt uniquement, reprise ciblée :

```powershell
& $p -u scripts\pfe\run_us_pfe_completion.py --stage sec --resume
& $p -u scripts\pfe\ohlcv\run_us_pfe_minute_worker.py
```

La collecte minute en fond écrit `progress.json`, `worker_status.json` et
des journaux séparés par tentative dans `workers/`. Un fichier `STOP`
dans sa racine demande un arrêt coopératif entre pages ; le retirer avant
la reprise. Aucun verrou PID n'est supprimé automatiquement. Les plafonds
réseau restent cumulatifs après reprise.

Contrôles réalisés : **66 tests nouveaux passent**, **102 tests de
régression passent** ; seul avertissement de concaténation pandas dans
l'ancien builder GNN. Le lecteur passe aussi ses cinq tests dans le venv
Python 3.10, les sept suites PFE y étant explicitement ignorées. Audit
réel : empreintes, clés, nombres finis, horloges et six scripts gelés ;
parité des voisins PFE, invariance des préfixes minute/fondamentaux,
expirations, absence de mélange avec le futur et reprise sans recalcul.
L'audit d'une collecte active ne certifie que les reçus terminés.
Le contrôle des clés API et du contact SEC sur **4 993 artefacts texte**
n'a trouvé aucune occurrence ; les identifiants ne sont pas affichés.

Pour l'analyse exploratoire suivante : travailler par bloc, distinguer
masques et valeurs, puis retirer constantes/doublons et filtrer la
redondance **sur TRAIN uniquement**. Les statistiques annuelles présentes
ici servent à l'inventaire, pas à choisir des features avant un test tenu
à l'écart. Les répétitions hourly de fondamentaux ou d'états politiques
n'ajoutent pas autant d'observations indépendantes.

## Sources et contrats

Les [API EDGAR officielles](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
et les [règles d'accès SEC](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data)
décrivent l'accès public et l'identification du client ; aucun compte ni
clé SEC ne sont requis. Les faits sont reçus maintenant, pas démontrés
comme distribués à leur acceptation historique.

Les unités viennent des pages FRED
[DEXUSEU](https://fred.stlouisfed.org/series/DEXUSEU),
[DEXJPUS](https://fred.stlouisfed.org/series/DEXJPUS),
[DEXTAUS](https://fred.stlouisfed.org/series/DEXTAUS),
[WTI spot](https://fred.stlouisfed.org/series/DCOILWTICO) et
[Henry Hub spot](https://fred.stlouisfed.org/series/DHHNGSP).
Le contrat COT est celui des
[archives CFTC e-mini S&P 500](https://www.cftc.gov/sites/default/files/files/dea/cotarchives/2026/futures/deacmesf051926.htm).

L'[histoire institutionnelle House](https://history.house.gov/Institution/Presidents-Coinciding/Party-Government/)
source les majorités retenues ; les CSV et versions publiques sont listés
par [UCDP](https://ucdp.uu.se/downloads/olddw.html), les revenus par
[TSMC](https://investor.tsmc.com/english/monthly-revenue/2026).
La direction du ratio LSE `split_to/split_from` est qualifiée sur le
[split Netflix officiel](https://www.sec.gov/Archives/edgar/data/1065280/000106528025000450/nflx-20251114.htm)
et la réponse fournisseur conservée ; elle ne qualifie pas l'ajustement
des bougies ni les bases des dividendes.
