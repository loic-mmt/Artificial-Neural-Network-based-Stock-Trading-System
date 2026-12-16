# Collecte OHLCV US hourly avec PFE

Collecte initiale du 14 octobre 2026. Le périmètre est le même univers de
143 tickers que les benchmarks US, de `2005-01-03T00:00:00Z` inclus à
`2026-10-14T00:00:00Z` exclu. Seules les bougies sont collectées : aucune
feature, label, covariance ou fenêtre d'entraînement n'est créée.

Étape suivante réalisée séparément : [features PFE sur la dernière année,
inventaire exploratoire et estimation de taille](us-hourly-pfe-features.md).
Les comptes ci-dessous restent ceux de la collecte OHLCV, sans features.

## Résultat local

Collecte terminée, sans échec restant. Les 143 tickers demandés sont traités :
142 ont un Parquet validé, `BRK-A` est indisponible chez cette source.

| Mesure | Valeur |
| --- | ---: |
| Bougies validées | 8 452 687 |
| Parquets par ticker | 142 |
| Taille cumulée des Parquets Zstd | 197 273 556 octets, soit 188,13 Mio |
| Pages de requêtes hourly | 3 124 |
| Collections raw auditées, metadata et probes inclus | 144 |
| Pages raw auditées, copies processed et complétions incluses | 3 414 |
| Taille des pages raw, copies processed incluses | 1 216 801 135 octets |
| Observations EXC en quarantaine | 3 |
| Tests offline | 11 réussis |
| Features créées | 0 |

Les trois observations EXC ont un `low=0`, les 6 mai 2010 à 18:00, 19:00
et 23:00 UTC. Les réponses d'origine et les pages de quarantaine sont
conservées. Le Parquet EXC contient 54 471 observations valides, dont
352 avec volume nul : un volume nul n'est pas un prix nul et n'est pas exclu.

Le hash et le schéma des 142 Parquets, leurs comptes, bornes, unicité et
valeurs OHLCV ont été revérifiés. Les 142 collections de bougies sont
complètes au sens collecte et les empreintes raw PFE sont validées. Cela
ne prouve pas la complétude historique du marché.

### Principaux débuts d'historique plus tardifs observés

| Ticker | Première bougie reçue, date UTC | Bougies |
| --- | --- | ---: |
| BKNG | 27 février 2018 | 29 532 |
| GOOGL | 3 avril 2014 | 47 983 |
| HON | 26 juin 2026 | 1 190 |
| LIN | 31 octobre 2018 | 28 700 |
| MDLZ | 2 octobre 2012 | 39 469 |
| NEE | 23 juin 2010 | 47 290 |
| RTX | 3 avril 2020 | 25 083 |
| SCHW | 20 décembre 2005 | 55 685 |
| SPGI | 28 avril 2016 | 31 610 |
| T | 1er décembre 2005 | 70 633 |

Ne pas supposer que chaque titre couvre tout 2005-2026. L'éligibilité des
futurs splits TRAIN/inner/OUTER doit être refixée avant les features et labels,
sans sélection par performance ni remplacement rétrospectif des symboles.

Sources locales : [rapport final](../../../../data/external/lse/us-hourly-20261014/report.json),
[inventaire](../../../../data/external/lse/us-hourly-20261014/inventory.json),
[recette](../../../../data/external/lse/us-hourly-20261014/recipe.json)
et [tests du collecteur](../../../../tests/pfe/ohlcv/test_download_us_hourly_pfe.py).
Les compteurs `new_requests` et `response_bytes` du rapport concernent la
dernière invocation : une reprise complète peut ne faire que trois nouveaux
appels, tout en réutilisant les milliers de pages déjà archivées.

## Source et accès

J'utilise [PFE](https://github.com/loic-mmt/PFE), révision figée
[`c300737`](https://github.com/loic-mmt/PFE/tree/c300737e35f9fe7e4d2b5449e803f87270f1f8cf).
Le runner PFE existant ne propose que `1m` et `1d`. L'adaptateur local
`scripts/pfe/ohlcv/download_us_hourly_pfe.py` réutilise son `LSEDataTransport`, son
`RawStore` immutable et `normalize_bars`, avec le timeframe natif `1h`.
Il ne modifie pas PFE ni les runners d'entraînement.

Le catalogue et `/meta` authentifiés annoncent l'accès `stocks/candles` en
`1h`. Le [SDK officiel LSE](https://github.com/londonstrategicedge/lse-data)
documente aussi ce timeframe. Le pilote AAPL du 5 au 9 octobre inclus a
fourni 80 bougies valides. Télécharger du `1m` pour les agréger serait
inutile pour cette collecte native ; il pourra être nécessaire pour les
features intrabar ou pour un nouvel alignement sur la session régulière.

Au premier inventaire, 142/143 tickers sont résolus :

- `BRK-B` est lié explicitement au symbole fournisseur `BRK.B`.
- `BRK-A` est absent du catalogue stocks reçu ; les requêtes directes
  `BRK-A` et `BRK.A` ne renvoient aucune bougie sur la période demandée.
  Aucune substitution par B.
- ETN, LIN et MDT restent dans l'univers : le champ `country` décrit le
  domicile de l'émetteur, pas la place de cotation US.
- Les débuts d'historique annoncés des ticks sont inégaux, parfois en 2026.
  Ils ne fixent pas le début des bougies : APD annonce des ticks à partir
  d'avril 2026, mais fournit des bougies dès janvier 2005. La collecte demande
  donc toute la période, conserve les trous et rapporte les premières et
  dernières bougies réellement reçues, sans présumer leur complétude.

Quotas annoncés lors de l'inventaire : historique sans restriction de mois,
5 000 lignes par appel, 200 appels/minute, deux requêtes simultanées,
15 Gio/semaine et 50 Gio/mois. Le runner utilise au plus 160 appels/minute
et deux workers, 10 000 appels et 8 Gio de réponses par invocation. Il ne
crée aucun job bulk : le plafond distinct de cinq exports par heure n'est
pas consommé. Les limites et refus du fournisseur restent applicables.

Les dates envoyées à `/candles` sont des ISO sans suffixe, explicitement
interprétées UTC. Le test authentifié accepte cette forme mais refuse `Z`
et `+00:00` sur cet endpoint. Les dates enregistrées sont timezone-aware UTC.

## Environnement isolé

PFE exige Python 3.12+. Le venv de trading Python 3.10 n'est pas modifié.
Sur ce PC, le runtime disponible Python 3.13 est utilisé dans
`.cache/pfe-hourly-venv`, avec les dépendances figées dans
`requirements/pfe/us_hourly_pfe_requirements.txt`.

Le checkout PFE est dans `.cache/PFE`. Ses modules Python sont chargés
directement ; le backend C++ n'est pas compilé pour un téléchargement.
Les calculs de features ne sont pas exécutés.

Pour reconstruire ce runtime sur le PC, à la racine du dépôt :

```powershell
py -3.13 -m venv .cache/pfe-hourly-venv
.\.cache\pfe-hourly-venv\Scripts\python.exe -m pip install -r requirements/pfe/us_hourly_pfe_requirements.txt
```

Il faut également un checkout PFE à la révision indiquée. Les données,
le checkout, le runtime et `.env` sont ignorés par Git. La clé `LSE_API_KEY`
est lue dans `.env` et n'est transmise qu'en header à l'API LSE officielle.
Pas de clé dans les arguments, pages, manifests, rapports ou logs ; les
redirects et corps d'erreur fournisseur sont refusés/masqués par PFE.

## Commandes

Inventaire seul, sans nouvelles bougies :

```powershell
.\.cache\pfe-hourly-venv\Scripts\python.exe -u scripts/pfe/ohlcv/download_us_hourly_pfe.py --stage discover --resume
```

Téléchargement ou reprise de la même collection :

```powershell
.\.cache\pfe-hourly-venv\Scripts\python.exe -u scripts/pfe/ohlcv/download_us_hourly_pfe.py --resume
```

Retirer `--resume` uniquement pour une nouvelle destination vide. Changer
l'univers, les bornes ou les paramètres de pagination exige une nouvelle
destination/snapshot. Le script vérifie le checkout PFE figé et inchangé.

Le pilote est conservé dans `data/external/lse/us-hourly-pilot-20261014`.
Tests offline, dans le runtime PFE :

```powershell
.\.cache\pfe-hourly-venv\Scripts\python.exe -m pytest tests/pfe/ohlcv/test_download_us_hourly_pfe.py -q
```

## Livrables et reprise

Destination principale : `data/external/lse/us-hourly-20261014`.

| Fichier ou dossier | Rôle |
| --- | --- |
| `recipe.json` | Univers et requête figés, bornes, pagination, révision PFE. |
| `inventory.json` | Bindings, catalogue sélectionné et quotas du premier audit. |
| `raw/` | Pages fournisseur, paramètres sans secret, réception et manifests SHA-256 PFE. |
| `processed/<ticker>.parquet` | `timestamp,ticker,open,high,low,close,volume`, sans features. |
| `report.json` | Progression atomique, volumes, échecs, couverture observée et fichiers vérifiés. |

La progression porte sur les tickers terminés, pas sur toutes les pages déjà
collectées. Les appels sont paginés par fenêtres de 365 jours et, si la limite de lignes est
atteinte, continuent depuis la dernière bougie plus une heure. Les bornes
sont filtrées localement en intervalle semi-ouvert. Les doublons identiques
de frontière sont dédupliqués ; une observation contradictoire est refusée.

Les pages terminées ne sont pas retéléchargées. Un ticker interrompu réutilise
ses pages brutes enregistrées et reprend les pages restantes. Un ticker
complet exige que son Parquet soit encore présent et que son hash concorde.
Les réponses sans bougies et symboles absents sont distingués des erreurs.
`features_computed=false` reste explicite dans le rapport.

`Ctrl+C` annule les tickers encore en attente ; les requêtes en cours peuvent
prendre jusqu'à leur timeout avant l'arrêt. Une nouvelle invocation avec
`--resume` conserve les pages et reprend les tickers incomplets.

Les Parquets forment un panel partitionné par ticker : il n'est pas nécessaire
de matérialiser tout l'univers dans un fichier pour l'étape suivante.

## Contrôles et limites avant les features

- UTC, tri, unicité, alignement horaire et cohérence OHLC vérifiés par PFE.
  Prix strictement positifs, volume fini et non négatif. Aucune interpolation.
  Les observations avec prix OHLC non positif, rencontrées sur EXC, sont
  archivées intégralement dans des pages `quarantine-*` et exclues du Parquet
  validé ; leur nombre est explicite dans le rapport. Le raw original reste
  inchangé. Les autres incohérences continuent de provoquer un refus.
- Les bougies natives incluent les horaires étendus. La grille à l'heure UTC
  ne s'aligne pas sur l'ouverture régulière 09:30 New York : une bougie
  09:00 locale peut mélanger pré-marché et séance régulière. Le compteur
  `outside_9_to_16_clock_rows` est un diagnostic de clock, pas un audit RTH.
- Ajustement des prix/volumes, historique de publication, calendrier exact,
  source des cotations et complétude restent non qualifiés. Une date de bougie
  n'est pas une preuve de disponibilité historique ; la réception est conservée
  dans les pages raw, sans être rétrodatée.
- Le choix des 143 tickers est rétrospectif et survivant. Une longue couverture
  reçue ne rend pas l'univers historique point-in-time.
- La licence du SDK ne permet pas de redistribuer les données. Conserver les
  [conditions LSE](https://londonstrategicedge.com/terms/) avec la qualification.

Avant de créer les features, l'étape suivante devra estimer les tailles à
partir des lignes réellement collectées, du dtype, des masques et des fenêtres,
sans multiplier inutilement les timeframes. Puis calculer des candidats
bornés et sélectionner sur TRAIN seulement : disponibilité, quasi-constance,
redondance/corrélation après normalisation et stabilité. Une covariance faible
ne prouve pas une information prédictive ; ne pas filtrer sur OUTER/holdout.
Les 2 999 colonnes possibles ne sont ni une cible à matérialiser ni toutes
calculables à partir d'OHLCV hourly seul.

Ce premier census est maintenant isolé dans le
[pilote de features d'un an](us-hourly-pfe-features.md), sans modifier les
Parquets OHLCV ni les garanties de la collecte.
