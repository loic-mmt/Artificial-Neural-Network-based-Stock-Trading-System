# Features OHLCV hourly PFE : pilote d'un an

Je matérialise les candidats OHLCV sur **un an seulement**, du
14 octobre 2025 inclus au 14 octobre 2026 exclu, soit les bougies jusqu'au
13 octobre 2026 inclus. La borne est celle de la
[collecte figée](us-hourly-pfe.md), pas la date d'une prochaine exécution.
Ce pilote mesure le stockage et prépare l'exploration ; il ne sélectionne
pas de features, ne crée aucun label et ne lance aucun entraînement.

## Résultat local

Calcul terminé le 15 octobre 2026, sans échec restant. Les 142 fichiers ont
été revérifiés : schéma, nombre de lignes, tri/unicité des clés, bornes
annuelles et clôture structurelle. Une reprise complète vérifie les sources,
Parquets, profils et catalogues : **142 réutilisés, zéro recalcul**.

| Mesure | Valeur |
| --- | ---: |
| Tickers et Parquets | 142 |
| Observations de l'année cible | 525 136 |
| Observations par ticker | 1 190 à 3 995 |
| Colonnes stockées hors trois identifiants | 1 949 |
| Candidats hors trois masques de présence | 1 946 |
| Cellules numériques | 1 023 490 064 |
| Parquets annuels mesurés | 4 836 256 695 octets, **4,50 Gio** |
| Matrice annuelle dense float64 | **7,63 Gio** |
| Matrice annuelle dense float32, théorique | **3,81 Gio** |
| Profils par ticker, cumulés | 10 242 835 octets, 9,77 Mio |
| Proportion de cellules manquantes | 4,45 % |
| Colonnes entièrement NaN sur les 142 titres | 29 |
| Colonnes constantes parmi leurs valeurs observées | 7, dont les trois masques |
| Historique source réellement collecté | 8 452 687 observations |
| Ratio lignes historiques / année pilote | 16,096 |
| Projection Parquet historique, pondérée par ticker | **72,47 Gio** |
| Projection Parquet historique, ratio global | 72,50 Gio |
| Matrice historique dense float64 | **122,74 Gio** |
| Matrice historique dense float32, théorique | **61,37 Gio** |
| Matrice de covariance 1 949 × 1 949 en float64, hors calcul | 28,98 Mio |
| Séquences annuelles float32 contexte 60, matérialisation naïve | Environ **228,77 Gio** |

Le stockage annuel mesuré inclut les trois identifiants et les métadonnées
Parquet ; les tailles denses ne comptent que les 1 949 colonnes numériques.
Le ratio temporel n'est pas 21 : les horaires reçus et les débuts d'historique
varient fortement entre titres.

Les 29 colonnes vides se répartissent ainsi, sans suppression :

| Famille | Colonnes vides | Cause |
| --- | ---: | --- |
| Calendrier | 12 | Positions/comptages de sessions sans calendrier d'exchange fourni. |
| Session | 8 | Open exact, opening range de 15 minutes et gaps exacts non reconstructibles sur cette grille H1. |
| Complexité | 9 | Hurst en fenêtre 5, qui requiert au moins 8 observations ; coefficients FFT `k3` absents de la rFFT de longueur 5, pour trois signaux. |

Les sept constantes observées sont les trois
`complexity.price_sign_entropy_w{5,20,60}`, `calendar.is_year_start` et les
trois `calendar.mask.schedule_*`. Cela décrit ce panel, pas une règle de
sélection historique. Les autres colonnes peuvent être constantes ou vides
sur certains titres : consulter les profils et `tickers_observed` /
`tickers_constant` avant de conclure.

## Périmètre

Les 142 titres effectivement téléchargés sont conservés, y compris ceux
dont l'historique est court. `BRK-A` reste absent ; aucun remplacement.
Les données sont relues localement : aucun appel LSE, aucune lecture de
clé API, aucun téléchargement minute supplémentaire.

| Paramètre | Choix |
| --- | --- |
| Source | 142 Parquets OHLCV validés, `data/external/lse/us-hourly-20261014/processed`. |
| PFE | Révision figée `c300737e35f9fe7e4d2b5449e803f87270f1f8cf`, sources suivies inchangées. |
| Timeframe | `1h` natif fournisseur, horaires étendus conservés. |
| Fenêtres | 5, 20 et 60 **observations**, pas 5/20/60 jours. |
| Gaps | `gap_policy=allow`, trous conservés, aucune bougie synthétique. |
| Amorçage | Au plus 1 000 observations strictement antérieures à la borne de début, par ticker. |
| Sortie | Uniquement l'année cible ; l'amorçage n'est pas exporté. |
| Calcul et stockage | `float64`, Parquet Zstd niveau 3, un fichier par ticker. |
| Identifiants | `timestamp` UTC d'ouverture, `ticker`, `structural_bar_close`. |
| Disponibilité structurelle | Ouverture + une heure ; **pas** une certification de publication historique. |
| Absence | NaN/null conservés ; ni zéro de remplacement, ni interpolation, ni suppression automatique. |
| Adaptateur causal | Pivots de séance précédente masqués avant la première bougie régulière observée du jour local. |

Traverser les trous est explicite : avec le reset par défaut, les nuits et
week-ends réinitialiseraient les indicateurs et empêcheraient souvent les
fenêtres de 60 observations de se remplir. Les rendements entre observations
peuvent donc traverser une nuit ou plusieurs jours ; ils ne représentent pas
tous une heure d'horloge. `gap_rows` est rapporté par ticker, sans combler les trous.

Les indicateurs récursifs, cumuls et âges sont initialisés sur ce préfixe
borné. Ils ne sont **pas garantis identiques** à une exécution commencée en
2005 : EMA, OBV, âge d'un pattern et ZigZag peuvent dépendre de cet historique.
HON n'a pas d'amorçage antérieur à l'année cible ; ses NaN initiaux restent
visibles. Pour une future production historique, il faudra figer à nouveau
la politique d'état et vérifier la stabilité à la longueur d'amorçage.

## Catalogue

Les 14 groupes natifs de `compute_features` sont appelés. Le groupe
`calendar` produit deux préfixes, `calendar.*` et `session.*`.

| Famille de colonnes | Colonnes stockées |
| --- | ---: |
| Prix transformés | 9 |
| Rendements | 18 |
| Bougies | 17 |
| Statistiques glissantes | 510 |
| Volatilité | 47 |
| Tendance | 58 |
| Volume et liquidité proxy | 48 |
| Niveaux et drawdowns | 45 |
| Séquences et autocorrélations | 39 |
| TA-Lib et extensions | 391 |
| Patterns et âges/fréquences | 305 |
| Complexité, entropie et fréquence | 261 |
| Structure et pivots confirmés | 49 |
| Calendrier civil | 45 |
| Horloge et descripteurs de session | 107 |
| **Total stocké hors identifiants** | **1 949** |

Le total contient trois masques `calendar.mask.schedule_*` :
**1 946 candidats hors masques**. L'alias exact `returns.open_gap` est omis
explicitement, `returns.gap` est conservé. Aucune autre redondance n'est
retirée. Le chiffre de 2 999 features possibles ne s'applique pas à ce
périmètre OHLCV seul : références, macro, fondamentaux, news, options,
politique/conflits, COT, graphes et intrabar ne sont pas construits. Les
sorties de modèles linéaires walk-forward sont également hors de ce census
direct : aucun modèle auxiliaire n'est entraîné.

Le calendrier est celui fourni par PFE à la révision figée, avec timezone
`America/New_York`. Aucun calendrier de bourse certifié ni calendrier
historique d'early closes n'a été ajouté. Les colonnes qui le demandent
restent NaN, leurs masques valent zéro.

La grille horaire native n'a pas de bougie commençant à 09:30 locale.
L'opening range de 15 minutes, le rendement depuis l'open exact et certains
gaps de session ne sont donc pas reconstructibles fidèlement : leurs NaN
ne sont pas corrigés avec des approximations. Les niveaux observés en
séance ne constituent pas une validation du calendrier NYSE/Nasdaq.

Un test sur EXC a détecté une limite de PFE à cette révision : l'agrégation
journalière peut rendre des pivots de séance précédente visibles en
pré-marché seulement si des bougies régulières existent plus tard dans la
journée. La présence future d'une séance modifierait donc des NaN passés.
L'adaptateur local conserve toutes ces colonnes mais les masque avant la
première bougie régulière **déjà observée** du jour. Les sources PFE ne sont
pas modifiées. Les premiers fichiers sans ce garde, conservés dans
`one-year-20251014-20261014` et `pilot-one-year`, sont provisoires et ne
doivent pas servir à l'exploration finale ni à l'entraînement.

## Livrables

Destination : `data/derived/pfe-us-hourly/one-year-20251014-20261014-causal-v1`.
Les datasets et le runtime restent ignorés par Git ; scripts, tests et
documentation restent versionnables.

| Fichier ou dossier | Contenu |
| --- | --- |
| `recipe.json` | Sources et SHA-256, année cible, fenêtres, gaps, amorçage, versions et hash du backend/builder. |
| `features/<ticker>.parquet` | Panel large de l'année cible, sans labels ni copie de l'OHLCV brut. |
| `profiles/<ticker>.parquet` | Comptes valides/nuls, zéros, minimum, maximum, moyenne et moment centré par colonne. |
| `receipts/<ticker>.json` | Terminaison atomique, bornes, amorçage, tailles et hashes des deux Parquets. |
| `catalog.json` | Noms ordonnés, dtype et description PFE des colonnes. |
| `feature_inventory.parquet` et `.csv` | Inventaire agrégé : couverture, dispersion, constance, disponibilité par ticker et famille. |
| `report.json` | Taille mesurée, projection sur les lignes collectées de toute la durée, comptes et détail par ticker. |
| `progress.json` | Nombre de tickers terminés ; pas un pourcentage des cellules déjà calculées. |
| `validation.json` | Comparaison Python/C++ et invariance de préfixe sur trois titres réels. |

L'inventaire porte sur l'année complète à des fins **exploratoires**. Sa
colonne `scope=exploratory_full_year_not_train_selection` rappelle qu'il ne
peut pas servir de sélection ajustée sur un futur test. Les moments sont
fusionnés par ticker sans charger le panel entier. Les colonnes entièrement
nulles ou constantes sont signalées, pas effacées.

## Estimation de taille

La projection utilise les **8 452 687 observations réellement reçues**,
pas 21 années supposées complètes pour tous les titres. Deux estimations
Parquet sont rapportées :

- globale : taille annuelle × lignes historiques / lignes annuelles ;
- par ticker : somme des tailles annuelles de chaque titre × son propre
  ratio historique/année. C'est cette dernière qui sert d'estimation principale.

Ce n'est pas une réservation de disque ni une garantie de compression.
La densité des patterns, les valeurs, les NaN et la couverture des horaires
changent selon les années. Les fichiers raw, l'OHLCV source, les copies,
profils, modèles, labels, caches et marges temporaires sont hors de la
projection principale des Parquets de features.

La taille dense est calculée séparément : `lignes × colonnes × octets`.
Elle ne prédit pas le pic RAM d'un pipeline pandas/NumPy : joins, normalisation,
copies, masques et buffers peuvent le multiplier. Le `float32` est une
projection théorique, **pas** une conversion effectuée ni validée numériquement.
Ne pas matérialiser toutes les séquences : un contexte 60 multiplie
inutilement le stockage de la matrice de base par environ 60.

## Exécution et contrôles

Le venv de trading Python 3.10 n'est pas modifié. Le runtime PFE Python 3.13
reste dans `.cache/pfe-hourly-venv`. Les noyaux C++ de PFE ont été compilés
localement, sans modifier leurs sources, avec Zig 0.14.1, pybind11 3.1.0,
`-O3 -fno-fast-math -ffp-contract=off`. Quatre workers CPU pour ce calcul,
trois par défaut dans le script, un thread de
calcul par worker ; aucun calcul CUDA ni modèle de trading.

Relancer le même dataset ou terminer un calcul interrompu :

```powershell
.\.cache\pfe-hourly-venv\Scripts\python.exe -u scripts/pfe/ohlcv/build_us_hourly_pfe_features.py --resume
```

La reprise vérifie chaque source, recette, Parquet terminé, profil et
catalogue par hash. Un ticker sans reçu final est recalculé ; un reçu final
invalide provoque un refus, pas un écrasement silencieux. Changer recette,
version, binaire ou script impose une nouvelle destination. Les workers
déjà actifs peuvent terminer leur ticker après une interruption ; aucune
reprise intra-ticker n'est promise.

Tests offline :

```powershell
.\.cache\pfe-hourly-venv\Scripts\python.exe -m pytest tests/pfe/ohlcv/test_download_us_hourly_pfe.py tests/pfe/ohlcv/test_us_hourly_pfe_features.py -q -p no:cacheprovider
```

Les 27 tests locaux passent, ainsi que les 64 tests du backend PFE.
Contrôles supplémentaires sur AAPL, EXC et HON : même masque de NaN et
parité Python/C++ à `atol=1e-10, rtol=1e-9` ; ajouter des observations
futures ne modifie pas les features du préfixe, à origine d'amorçage égale.
Quatre arrêts de préfixe sont contrôlés par titre, après le garde causal.
L'écart absolu maximal Python/C++ sur ces trois échantillons est de
`1,71e-13`, avec masques de NaN identiques.
Cela contrôle le calcul causal, pas la disponibilité historique du fournisseur.

Pour reconstruire uniquement le backend sur ce PC, après le
[runtime et checkout figés](us-hourly-pfe.md#environnement-isolé), si le
binaire est absent :

```powershell
.\.cache\pfe-hourly-venv\Scripts\python.exe -m pip install -r requirements/pfe/us_hourly_pfe_native_requirements.txt
.\.cache\pfe-hourly-venv\Scripts\python.exe scripts/pfe/build_pfe_native.py
```

Une destination distincte avec `--backend python` reste possible mais plus
lente. Ne pas réutiliser une recette C++ comme si les deux binaires étaient
identiques bit à bit.

Lire quelques colonnes pour l'exploration, sans charger les 1 949 :

```python
from pathlib import Path
import pandas as pd

root = Path("data/derived/pfe-us-hourly/one-year-20251014-20261014-causal-v1")
inventory = pd.read_parquet(root / "feature_inventory.parquet")
aapl = pd.read_parquet(root / "features/AAPL.parquet", columns=[
    "timestamp", "ticker", "returns.log", "volatility.atr_relative_w20",
])
```

## Suite : exploration puis sélection TRAIN-only

L'étape suivante pourra examiner couverture par ticker/période, dispersion,
quasi-constance, duplications, échelles, stabilité et redondance. Pour une
covariance/corrélation utile : qualifier les NaN, normaliser sur TRAIN et
éviter que les niveaux de prix/volume ou le pooling des tickers dominent les
relations. Une faible covariance ne démontre pas un pouvoir prédictif.

La sélection finale et les seuils seront ajustés sur TRAIN/inner seulement,
avec colonnes, imputations et transformations gelées pour validation/test.
Ce pilote récent ne constitue ni une validation historique multi-régime,
ni un univers point-in-time, ni un benchmark de trading. Les limites source
sur ajustements, timestamps de publication et survivance restent applicables.

Sources : [builder](../../../../scripts/pfe/ohlcv/build_us_hourly_pfe_features.py),
[tests](../../../../tests/pfe/ohlcv/test_us_hourly_pfe_features.py),
[rapport local](../../../../data/derived/pfe-us-hourly/one-year-20251014-20261014-causal-v1/report.json),
[inventaire local](../../../../data/derived/pfe-us-hourly/one-year-20251014-20261014-causal-v1/feature_inventory.csv).
