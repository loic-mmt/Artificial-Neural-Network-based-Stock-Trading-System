# Features PFE supplémentaires : année hourly US

Complément du 15 octobre 2026 : les [secteurs corrigés et relations GNN](../graph/us-sector-relations.md)
sont produits dans un nouveau sidecar versionné. Les 253 colonnes ci-dessous,
indépendantes de l'ancien mapping sectoriel, restent inchangées.

Je complète le [pilote OHLCV](../ohlcv/us-hourly-pfe-features.md) sur les mêmes
**142 actions**, du **14 octobre 2025 inclus au 14 octobre 2026 exclu**.
Les nouveaux blocs sont des fichiers séparés : aucun remplacement des
Parquets existants, aucun entraînement de benchmark, aucune sélection par
performance et **aucun nouvel appel LSE**. La collecte options continue.

## Résultat local

Calcul et contrôle terminés le **15 octobre 2026**. Les 142 nouveaux
Parquets locaux ont les mêmes clés annuelles que le premier pilote.

| Mesure | Résultat |
| --- | ---: |
| Titres / lignes locales | 142 / 525 136 |
| Colonnes locales supplémentaires | 253, dont neuf masques |
| Parquets locaux supplémentaires | 423 682 457 octets, **404,06 Mio** |
| Matrice locale dense float64, hors clés | **0,99 Gio** |
| Colonnes locales entièrement manquantes | 0 |
| Colonnes locales constantes parmi les valeurs observées | 32 |
| Contexte partagé macro/VIX | 4 031 instants × 54 colonnes |
| Parquet du contexte partagé | 180 211 octets |
| Contexte : colonnes entièrement manquantes / constantes observées | 0 / 7 |
| Options transformées à 10 h 25 UTC | 6/141 titres, 23 333 lignes × 36 colonnes |
| Parquets des six ajouts options | 3 604 375 octets |
| Tests projet / tests officiels PFE | **63 / 99 passent** |

Les 32 constantes locales incluent des diagnostics et masques : aucun
retrait automatique fondé sur toute l'année. Les profils permettront de
faire les exclusions nécessaires sur TRAIN. Le rapport options reste
**partiel** et progresse avec la collecte existante ; un suiveur local est
actif en arrière-plan, sans requête réseau propre. Son état est dans
`options/watcher.json`, ses journaux dans `options/logs/`.

`validation.json` atteste les empreintes des sorties, les clés, les valeurs
finies et la maturité des erreurs sur les 142 titres. Les cinq sources
figées du collecteur options, ses versions et le binaire natif PFE sont
inchangés. Scan des 134 fichiers de collecte contexte : aucune occurrence
de la clé FRED. Ces contrôles ne certifient pas une disponibilité historique
PIT ; les conventions reconstruites sont décrites ci-dessous.
Une reprise complète des trois blocs a été vérifiée : aucun recalcul des
features déjà produites. Les six ajouts options conservent également les
heures absentes en NaN et les clés exactes de leurs sources.

## Périmètre et sorties

Racine : `data/derived/pfe-us-hourly/additional-20251014-20261014-v1/`.

| Bloc | Colonnes numériques | Calcul |
| --- | ---: | --- |
| Cross-section | 42 | Six métriques × rang percentile, z-score, écart à la moyenne, moyenne, écart-type population, effectif et masque. |
| Calendrier XNYS et cycle électoral | 28 | Douze positions/frontières de séances, trois masques, treize variables électorales déterministes. |
| OLS + Ridge walk-forward | 22 | Onze sorties par modèle ; trois prédicteurs, horizon cinq observations. |
| Transformations OHLCV ciblées | 44 | Huit entrées, retards/différences 1 et 5, z-score glissant 20 ; deux paires d'interactions. |
| Références marché locales | 117 | Treize ETF × deux fenêtres × quatre métriques, plus treize âges. |
| **Total `local/features/<ticker>.parquet`** | **253** | 244 candidats et neuf masques ; une ligne par observation OHLCV annuelle. |
| Contexte externe partagé | 54 | Sept séries ALFRED × sept variables ; quatre variables VIX ; masque PIT nul. |
| Transformations options | 36 | Six entrées × cinq transformations, quatre interactions, deux mesures de durée. |

Le contexte externe est stocké **une seule fois** dans
`context/features/GLOBAL.parquet`. Les transformations options sont dans
`options/features/<ticker>.parquet` ; seules les sources terminées et munies
d'un reçu sont consommées. Les fichiers orphelins/en cours sont ignorés.

Chaque bloc contient son catalogue, les Parquets, les profils, un inventaire
exploratoire, les reçus SHA-256 et un rapport de complétion. La recette fige
le code, PFE et les versions utilisées. `--resume` refuse les changements
d'entrées enregistrées ou de fichiers produits. Les profils ne deviennent
pas une sélection de features sur toute l'année.

Les trois clés restent `timestamp` UTC d'ouverture, `ticker` et
`structural_bar_close = timestamp + 1h`. Les variables à décision explicite
sont évaluées à cette **clôture structurelle**, pas à l'ouverture. Ce décalage
ne certifie pas l'heure réelle de livraison des données historiques.

## Cross-section : mêmes instants et horizons

Les six entrées sont `returns.open_close`, `returns.log`,
`returns.log_w20`, `candles.range_relative`,
`volatility.atr_relative_w20` et `volume.relative_w20`.

Je compare seulement les observations présentes au **même timestamp**.
Les rendements entre observations sont regroupés également par début
d'horizon : une action dont la bougie précédente manque n'est pas comparée
à un rendement d'une heure. Les deux fenêtres ATR/volume sont également
partitionnées par leur début observé. Un groupe d'une seule action reste
masqué ; l'effectif est conservé. Une variance nulle donne un z-score NaN.
Pas de cours reporté depuis une ancienne bougie ni de valeur manquante
transformée en zéro. Les fenêtres restent des nombres d'observations,
pas une durée fixe en heures civiles.

Le rang utilise les rangs moyens des ex æquo divisés par N ; l'écart-type
est population (`ddof=0`). L'écart à la moyenne est une différence dans
l'unité du signal, pas un ratio instable autour de zéro.

L'adaptateur vectorisé reproduit les statistiques de
`pfe.compute_cross_sectional_features`, avec tests de parité, plutôt que
de relancer des jointures as-of canoniques sur plusieurs millions de
lignes. Aucun mélange entre timestamps ou ajustement appris sur le futur.

**Pas de regroupement sectoriel historique.** Les secteurs locaux sont
statiques, sans disponibilité datée ; certaines lignes associent même
`Technology` à `sector_bucket=materials`. Je ne présente pas ces champs
comme une classification fiable à l'époque. Les 142 titres constituent
un univers courant figé, pas un univers historique sans biais de survie.

## Contexte marché : daily disponible avant la décision

Sources déjà locales : `us_market_context_daily.parquet` pour les ETF,
`mt5_stocks_us_daily_clean.parquet` pour les actions. Références :
`SPY`, `QQQ`, `XLB`, `VOX`, `XLE`, `XLF`, `XLI`, `XLK`, `XLP`, `VNQ`,
`XLU`, `XLV`, `XLY`. Les onze derniers sont des comparaisons directes aux
ETF sectoriels disponibles, **pas** l'affectation sectorielle d'une action.
`VOX` et `VNQ` ne sont pas renommés artificiellement `XLC` ou `XLRE`.

PFE calcule la performance relative cumulée, le bêta, la corrélation et
l'effectif sur **20 et 60 séances daily**. Les rendements de l'action et
de la référence utilisent les mêmes dates économiques et les mêmes
clôtures reconstruites ; jamais un rendement hourly face à un rendement
daily. Il faut une fenêtre complète de rendements appariés.

L'horaire de livraison du daily local n'est pas documenté. Convention
exploratoire explicite : date économique → clôture XNYS reconstruite ;
disponibilité → **minuit New York du jour calendaire suivant**. Ce n'est
ni une publication attestée ni une garantie que le fournisseur calcule
exactement la même clôture. Ajustements de prix inconnus : les splits et
différences de fournisseurs peuvent fausser les statistiques.

Les entrées antérieures à avril 2025 sont exclues de ce bloc ; elles ne
sont pas nécessaires à l'amorçage de 60 séances. L'âge de la référence
reste visible. Après **quatre jours** sans mise à jour exploitable, les
statistiques sont NaN. Le daily local s'arrête au 29 septembre 2026 : les
derniers jours du pilote ne reçoivent donc pas un contexte perpétuellement
forward-fillé. Qualification historique PIT : **non**.

## OLS et Ridge : cibles arrivées à maturité

`pfe.compute_linear_features` utilise trois prédicteurs locaux :
`returns.log`, `candles.range_relative`, `volume.relative_w20`.
Deux modèles indépendants : OLS et Ridge (`alpha=1`), standardisation
apprise uniquement sur la fenêtre d'entraînement. Les coefficients
exportés sont reconvertis dans les unités des prédicteurs.

| Paramètre | Choix |
| --- | --- |
| Cible interne | Log-rendement de clôture à clôture, cinq observations plus tard. |
| Fenêtre d'entraînement | Au plus 250 exemples ; au moins 250 exemples valides. |
| Refit | Toutes les 20 observations. |
| Disponibilité des labels | À la décision i, seulement les cibles d'indices j ≤ i − 5. |
| Initialisation | Au plus 1 000 observations précédant l'année ; aucune exportée. |
| Gaps | `allow` : cinq observations peuvent traverser une nuit ou un week-end. |
| Sorties | Prédiction, prédiction/RMSE train, RMSE et R² train, N train, âge du modèle, intercept, trois coefficients, erreur réalisée. |

L'erreur réalisée à i compare la cible maintenant observée à la prédiction
émise en i − 5. Elle n'est **jamais datée à l'émission**. Les diagnostics
train ne sont pas une performance hors échantillon. L'initialisation sur
un préfixe borné n'est pas strictement celle d'un modèle refitté depuis 2005.

## Calendrier local

PFE utilise `exchange-calendars 4.13.2` : jours fériés, DST et clôtures
anticipées XNYS calculés localement, sans requête de prix. Le programme
fourni couvre intégralement 2025 et 2026 pour calculer les positions et
séances restantes du mois, trimestre et année. XNYS est un **proxy US
déclaré**, pas une validation de la place de cotation de chaque titre.
Un programme final rétrospectif ne prouve pas qu'une fermeture
exceptionnelle était annoncée à chaque ancienne décision.

Les nouvelles colonnes `calendar_xnys.*` correspondent aux douze colonnes
`calendar.*` entièrement vides du premier pilote et aux trois masques
associés. Pour une table fusionnée, utiliser cette correspondance explicite
pour renseigner ces colonnes, sans écraser silencieusement les autres
variables calendrier. Les huit features de séance nécessitant l'open exact
ou des bougies de 15 minutes restent hors de portée de cette grille H1.

Le cycle US est déterministe : année dans le cycle de quatre ans, sin/cos,
années présidentielles/midterms, jours avant/après les scrutins réguliers,
jour du scrutin et fenêtre post-midterm de neuf mois. PFE est évalué une
fois par date locale puis diffusé aux décisions du même jour. **Aucun parti,
résultat électoral futur ou état de conflit supposé.**

## Transformations ciblées

Huit entrées OHLCV : `returns.log`, `returns.log_w20`,
`candles.range_relative`, `volatility.atr_relative_w20`,
`volume.relative_w20`, `volume.amihud_proxy`, `trend.efficiency_w20`,
`volume.vwap_distance_w20`.

`pfe.transform_features` calcule les retards et différences 1/5 et le
z-score trailing 20, sans normalisation annuelle. Deux paires explicites,
chacune produit et ratio : rendement × volume relatif ; momentum × ATR
relatif. Les ratios à dénominateur nul restent NaN. Pas d'expansion
quadratique sur les 1 946 candidats existants.

Options : déséquilibre volume put/call, volume total, rendement intrabar
pondéré, amplitude relative pondérée, DTE pondérée et moneyness pondérée.
Mêmes transformations ; interactions déséquilibre × rendement et volume × DTE.
Les fenêtres et retards portent sur les **heures options effectivement
observées**, pas sur des nuits remplies par zéro. Les résultats sont remis
sur la grille OHLCV sans forward-fill : une heure sans observation options
reste NaN. L'âge depuis la précédente observation et la durée couverte par
20 observations sont exportés. L'amorçage commence au début de l'année
options : les premiers retards/z-scores sont légitimement manquants.

Les limites des [options reçues](../options/us-options-pfe.md) restent applicables :
prix/volumes agrégés seulement, pas d'IV/Greeks/OI inventés ; ajustements
des contrats et disponibilité historique non qualifiés.

## Sources externes récupérées

Collecte PFE du 15 octobre 2026, archives sous
`data/external/pfe-context/one-year-20251014-20261014-v1/`.
La clé FRED est lue dans l'environnement ou `.env`, jamais affichée,
incluse dans les identités archivées ou écrite dans les rapports.

| Source | Observations/vintages importés | État |
| --- | ---: | --- |
| CPIAUCSL | 79 | ALFRED, inflation. |
| UNRATE | 46 | ALFRED, chômage. |
| PAYEMS | 142 | ALFRED, emploi. |
| INDPRO | 221 | ALFRED, production industrielle. |
| DFF | 1 108 | ALFRED, Fed Funds effectif. |
| DGS2 | 790 | ALFRED, Treasury 2 ans. |
| DGS10 | 790 | ALFRED, Treasury 10 ans. |
| VIX Cboe | 9 294 | CSV officiel complet conservé ; sous-ensemble utilisé pour les features. |
| SEC | — | Contact applicatif réel `SEC_USER_AGENT` absent ; aucune collecte. |
| UCDP | — | `UCDP_API_TOKEN` et millésime couvrant la période absents ; aucune collecte. |

FRED : bornes économiques et real-time du 1er octobre 2023 au 13 octobre
2026, pour initialiser les fenêtres avant le pilote. Limites par série :
20 requêtes, 20 000 lignes source et 4 Mio. Les pages et réceptions sont
archivées ; la complétion porte sur les pages demandées. Je conserve tous
les vintages, y compris les valeurs nulles, pas seulement la valeur actuelle.
L'API fournit les [intervalles real-time](https://fred.stlouisfed.org/docs/api/fred/series_observations.html),
pas une heure intraday certifiée : une version devient disponible à minuit
New York **le lendemain de sa date de vintage**. `point_in_time=False`.

Sept variables par série : niveau, changement, variation relative,
z-score sur douze périodes économiques, âge de disponibilité, âge économique
et indicateur de révision. Expiration après sept jours pour les taux daily,
65 jours pour les séries mensuelles ; les âges restent visibles.

VIX : [historique officiel Cboe](https://www.cboe.com/tradable-products/vix/vix-historical-data).
L'archive originale garde sa réception réelle. Une adaptation séparée
reconstruit le daily au minuit NY suivant ; elle **ne transforme pas cette
réception actuelle en publication historique**. Niveau, rendement daily,
z-score 20 et âge ; expiration après quatre jours. Les conditions d'usage
du fournisseur restent à vérifier pour l'usage envisagé.

La [SEC](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
ne nécessite pas de clé sur ces API, mais son client PFE exige une
identification avec contact réel. Je n'en invente pas. Les fondamentaux
statiques déjà présents dans le daily ne sont pas recopiés dans le passé.
[UCDP](https://ucdp.uu.se/apidocs/) nécessite l'accès et une couverture
historique qualifiée ; pas de variable « aucun conflit » déduite d'un flux absent.

## Exécution et reprise

Runtime PFE isolé, **pas** le `.venv` d'entraînement :

```powershell
$py = ".\.cache\pfe-hourly-venv\Scripts\python.exe"
& $py scripts\pfe\context\download_us_pfe_context.py --resume
& $py scripts\pfe\context\build_us_pfe_additional_features.py --resume
```

Les dépendances additionnelles sont figées dans
`requirements/pfe/us_pfe_context_requirements.txt`. Elles ont été ajoutées sans
mettre à jour les versions du collecteur options en cours.

Pour surveiller seulement les nouveaux reçus options et transformer chaque
titre terminé, sans lancer de téléchargement :

```powershell
& $py scripts\pfe\options\watch_us_pfe_options_transforms.py
```

Vérification des noms/tailles/dates des reçus toutes les 30 secondes ; aucun
recalcul ni relecture des Parquets quand cette liste ne change pas. Le builder
vérifie les contenus et produit les ajouts seulement après un nouveau reçu.
Arrêt lorsque les 141 titres attendus sont présents. Un seul écrivain par
destination (`.writer.lock`) et un seul suiveur (`options/.watcher.lock`). Une sortie
normale ou Ctrl+C libère ce verrou. Après arrêt brutal, vérifier le PID
enregistré avant de traiter un verrou résiduel. Le fichier
`STOP_OPTIONS_TRANSFORMS` dans la racine des ajouts arrête coopérativement
ce suivi, sans toucher au collecteur LSE.
Le suivi ne se relance pas automatiquement après un redémarrage du PC ;
réexécuter la commande ci-dessus pour poursuivre les transformations.

Relecture des résultats : `local/report.json`, `context/report.json`,
`options/report.json` et les inventaires. Les joins doivent être validés
`one_to_one` pour les blocs par titre, `many_to_one` sur `timestamp` pour
le contexte partagé. Pas de remplissage implicite des NaN.

## Vérifications

Les tests ciblés contrôlent la parité cross-section avec PFE (ex æquo,
constantes, valeurs absentes), les horizons non mélangés, les fêtes et
clôtures anticipées, la disponibilité au minuit suivant, les dates de
vintage ALFRED, les labels arrivés à maturité, l'invariance au futur et
les reprises avec empreintes modifiées. Le suiveur est testé contre les
fichiers incomplets, le double écrivain et son marqueur d'arrêt.

Les 99 tests officiels PFE des blocs cross-section, références, OLS/Ridge,
calendrier/politique et FRED passent également sur le checkout figé.
Sur les données réelles AAPL, EXC et HON, les 401 premières observations
cibles ont été recalculées avec **seulement le préfixe disponible** :
transformations et sorties complètes OLS/Ridge identiques aux fichiers
produits. Cela vérifie le calcul, pas la provenance PIT des données source.

Commande de régression du projet :

```powershell
& $py -m pytest -q tests/pfe/context/test_us_pfe_additional_features.py tests/pfe/ohlcv/test_us_hourly_pfe_features.py tests/pfe/options/test_us_options_pfe.py tests/pfe/options/test_us_options_annual.py
```

Avant un benchmark : audit des prix/ajustements, de la couverture et des
horaires ; filtrage des constantes/corrélations **sur TRAIN seulement**,
avec purge adaptée aux cibles de cinq observations. Ce pilote ne démontre
aucun avantage prédictif des ajouts.
