# Options LSE/PFE : qualification de l'année pilote

Qualification du 15 octobre 2026 pour le même périmètre temporel que les
[features hourly](../ohlcv/us-hourly-pfe-features.md) :
`[2025-10-14T00:00:00Z, 2026-10-14T00:00:00Z)`.
Collecte annuelle **autorisée et lancée le 15 octobre 2026**, en arrière-plan.
Les exports et leurs features prix/volume sont traités progressivement ;
le dataset reste partiel tant que le rapport ne porte pas `status=complete`.
IV, greeks, open interest et reconstruction de premium sont hors périmètre.

## Collecte annuelle en cours

Le [runner](../../../../scripts/pfe/options/run_us_options_pfe.py) traite les 141 sous-jacents
résolus, un par un, puis crée immédiatement leur panel de features. `BRK-B`
reste indisponible, sans substitution. Les bornes annuelles sont figées ;
la couverture effective et ses trous restent visibles.

Premier titre validé avant le lancement autonome :

| AAPL annuel | Valeur |
| --- | ---: |
| Bougies de contrats H1 | 1 357 130 |
| Contrats distincts | 16 493 |
| Archive Parquet | 13 092 161 octets, 12,49 Mio |
| Première bougie d'option | 14 octobre 2025, 13:00 UTC |
| Dernière bougie d'option | 13 octobre 2026, 20:00 UTC |
| Lignes alignées sur l'OHLCV action | 3 954 |
| Heures avec observations d'options | 1 862 |
| Colonnes numériques stockées | 31, dont deux masques |
| Taille Parquet des features | 446,13 Kio |

Les 1 862 heures observées ne couvrent pas tous les horaires étendus de
l'action. Leur absence n'est pas remplie par zéro ni par les valeurs de
l'heure précédente. Cela ne qualifie pas non plus la complétude du marché.
Contrôles réels AAPL : SHA-256 fournisseur/local, huit sommes/ratios horaires,
alignement strict, absence de remplissage et invariance d'un préfixe de
32 observations après retrait du futur. Les 57 tests locaux passent.

### Features prix/volume

Le [builder](../../../../scripts/pfe/options/build_us_options_pfe_features.py) conserve
**29 candidats et deux masques**, sans sélection statistique ni label :

| Préfixe | Colonnes | Définition |
| --- | ---: | --- |
| `options.hour_volume.*` | 5 | Volumes call, put, total ; ratio put/call ; déséquilibre `(call-put)/(call+put)`. |
| `options.hour_all.*` | 8 | Contrats négociés, close moyen, close pondéré volume, rendement intrabar pondéré, range relatif pondéré, couverture volume des prix positifs, DTE pondéré, moneyness pondérée. |
| `options.hour_call.*` | 8 | Mêmes résumés, calls seulement. |
| `options.hour_put.*` | 8 | Mêmes résumés, puts seulement. |
| `options.mask.*` | 2 | Heure observée ; point-in-time certifié, qui reste zéro. |

PFE calcule le rendement `close/open-1` et le range `(high-low)/open`
**séparément par contrat**, avec l'API ciblée, sans calcul des 1 949
features OHLCV par contrat. L'adaptateur agrège ensuite ces mesures sur
l'heure et le sous-jacent. Les volumes utilisent le moteur de sommes/ratios
options PFE, alimenté par des lots horaires de **contrats négociés** : ce
ne sont pas des snapshots de chaîne ni des volumes journaliers, d'où le
préfixe distinct `hour_volume` et le masquage hors de l'heure exacte.

La moneyness est `strike/close_action` à la même heure. Le DTE compte les
jours calendaires à partir de la date UTC de la bougie, sans estimer une
heure de settlement. Tous strikes et maturités reçus sont conservés ; la
borne technique PFE de 7 300 jours est contrôlée explicitement, pas utilisée
pour éliminer silencieusement des contrats. Aucun classement par performance.

Les moyennes pondérées utilisent les volumes pour lesquels la mesure est
définie. Les ratios à dénominateur nul restent NaN. Les prix nuls restent
dans les archives et les sommes de volume ; les transformations PFE qui
exigent des prix positifs les excluent, avec couverture explicite. Une
archive annuelle vide produirait des features manquantes et un masque nul,
pas une activité nulle inventée.

Ces prix moyens mélangent strikes, maturités et contrats : ils ne représentent
pas le rendement d'un portefeuille d'options négociable. Ni multiplicateur
100, notionnel, sens acheteur/vendeur, positions de dealers ou premium total
ne sont déduits. Ajustements OHLCV actions, contrats ajustés et deliverables
ne sont pas réconciliés : la moneyness reste exploratoire. Disponibilité à
`bar_open+1h` supposée ; réception/revisions historiques non certifiées.

### Fichiers, progression et reprise

| Emplacement | Rôle |
| --- | --- |
| `data/external/lse/us-options-20251014-20261014/annual-v1/` | Recette, jobs, tentatives de création, logs, progression et archives PFE immutables. |
| `data/derived/pfe-us-options/one-year-20251014-20261014-price-volume-v1/` | Features et profils par ticker, reçus SHA-256, catalogue, inventaire et rapport agrégé. |
| `annual-v1/progress.json` | PID du collecteur, état courant, prochain contrôle, titre courant et comptes. |
| `annual-v1/logs/` | Sortie standard et erreurs du processus masqué, sans clé API. |
| `validation-first-ticker.json` | Audit réel AAPL avant lancement autonome. |

Les rapports/inventaires sont partiels et se mettent à jour après chaque
titre. L'inventaire est exploratoire sur l'année, **pas une sélection TRAIN**.
Les données/archives et `.env` restent ignorés par Git. Le venv d'entraînement
et les features OHLCV actions ne sont pas modifiés. Aucun calcul GPU.

Suivre la progression, depuis la racine du dépôt :

```powershell
Get-Content data/external/lse/us-options-20251014-20261014/annual-v1/progress.json
```

Après un arrêt, une fermeture de session ou un redémarrage du PC, relancer
la même recette ; pas besoin de recréer les jobs terminés :

```powershell
.\.cache\pfe-hourly-venv\Scripts\python.exe -u scripts/pfe/options/resume_us_options_pfe.py --resume
```

Reprise du **16 octobre 2026** : le collecteur s'était arrêté sur `O`,
après 98 titres, parce que LSE renvoyait `rows: null`. Le fichier était
complet et conforme au SHA-256 fournisseur ; son footer Parquet contient
**65 191 lignes**. Ce n'était donc pas une divergence entre deux nombres.
L'[adaptateur de reprise](../../../../scripts/pfe/options/resume_us_options_pfe.py) accepte
uniquement ce compteur explicitement inconnu, sans modifier les cinq
scripts de la recette gelée ni les anciennes features. Un compteur connu
divergent reste refusé, ainsi qu'une taille, une empreinte, un schéma,
un sous-jacent, des horloges ou des OHLCV non conformes.

Le job fournisseur conserve `rows: null` ; le compte mesuré porte
`archive_rows_source=parquet_footer`. Une preuve séparée dans
`annual-v1/recovery/<job_id>.json` enregistre les deux origines et
l'empreinte de l'adaptateur. Le transfert déjà complet est réutilisé et
conservé, sans nouveau téléchargement ni nouvel export pour `O`.
Les exports suivants et leurs features reprennent avec les quotas inchangés ;
le veilleur existant ajoute leurs transformations. **43 tests** de reprise,
options et minute passent hors réseau. Les six scripts gelés sont inchangés.
Les journaux du redémarrage sont dans `.cache/pfe-download-restarts/`.

Un verrou empêche deux collecteurs sur cette destination. Un nouveau départ
automatique du PC n'est pas configuré : le PC doit rester allumé, connecté,
sans veille. Arrêt coopératif du collecteur masqué :

```powershell
New-Item -ItemType File -Path data/external/lse/us-options-20251014-20261014/annual-v1/STOP
```

Le ticker/calcul en cours peut terminer. Avant reprise, retirer uniquement
ce marqueur si présent, puis utiliser `--resume` :

```powershell
Remove-Item -LiteralPath data/external/lse/us-options-20251014-20261014/annual-v1/STOP
```

Les GET transitoires sont réessayés au plus dix fois avec une minute de
recul. Un POST à résultat inconnu, un job expiré/échoué, une recette modifiée
ou un hash incohérent imposent une intervention : **pas** de recréation aveugle.
Les jobs sont enregistrés avant polling ; une intention est persistée avant
le POST. Les fichiers complets locaux sont réutilisés ; un transfert incomplet
est repris depuis son début, sans concaténation Range non vérifiée.

Bornes de sécurité : un processus, cinq tentatives au plus sur 3 605 secondes,
quota fournisseur relu avant chaque création, 512 Mio par archive et 12 Gio
d'archives complètes. Quotas de trafic hebdomadaire/mensuel et marge disque
revérifiés avant le téléchargement. Une attente de quota n'est pas un échec.
Le délai de 28–29 heures est indicatif, pas une garantie de fin.

Au bootstrap, le premier export AAPL a été conservé après correction du
plafond RawStore par défaut de 1 Mio vers les 512 Mio déjà configurés.
Aucune feature n'avait été créée ; ancienne recette et adoption du même job
sont journalisées dans `bootstrap-history/`, sans nouvel export. Seule la
copie temporaire `.part` est supprimée après validation/commit du raw intact.

## Résultats vérifiés

| Contrôle | Résultat |
| --- | --- |
| Catalogue options courant | 3 186 sous-jacents. |
| Correspondances avec les 142 titres OHLCV | 141 exactes ; `BRK-B` et son alias source `BRK.B` absents, pas de substitution. |
| `/options/flow`, AAPL/EXC le 14 octobre 2025 | Aucune ligne renvoyée. |
| Première ligne REST sur l'année demandée, AAPL/EXC/HON | 26 juin 2026, malgré un catalogue annonçant des ticks depuis 2014. |
| Prints REST AAPL, septembre et octobre 2026 | Présents ; IV et greeks fournis par le modèle du fournisseur. |
| Chaîne AAPL, expiration du 17 octobre 2025 | Aucune ligne ; une chaîne actuelle n'est pas un historique de snapshots. |
| Bougies REST d'un contrat récent avec `timeframe=1h` | Réponse à la minute : paramètre ignoré dans le test, malgré les résolutions annoncées dans `/meta`. |
| Bougies REST sans contrat, avec `underlying=AAPL` | HTTP 422 : ne permet pas la collecte annuelle de tous les contrats. |
| Export H1 historique AAPL, 14 octobre 2025 | **4 652 lignes, 97 865 octets**, Parquet téléchargé et vérifié. |
| Export tick historique AAPL, 14 octobre 2025, 13:30–13:31 UTC | **1 388 lignes, 21 340 octets**, Parquet téléchargé et vérifié. |

Ces tests réfutent l'usage du catalogue comme preuve de profondeur de chaque
endpoint. Les dates de début REST ne prouvent ni une absence de transactions
antérieures, ni une absence de news, ni une activité nulle.

### Champs des archives réellement reçues

- H1 : `ts, underlying, expiry, opt_type, strike, osi, open, high, low, close, volume`.
- Tick : `ts, underlying, expiry, opt_type, strike, price, size, exchange, conditions, osi`.

**Ni IV, ni greeks, ni open interest, ni bid/ask dans ces deux archives.**
Le format H1 n'a pas non plus `premium` total réellement échangé ni
`print_count`. `close × volume` ne reconstruirait pas le premium exact.
Il ne faut donc pas fabriquer ces champs pour satisfaire les normaliseurs
PFE ou présenter une estimation comme une mesure fournisseur.

Les APIs PFE `compute_option_features` acceptent des chaînes, prints et
bougies canoniques avec leurs contrats d'entrée propres. L'archive H1 doit
recevoir un adaptateur explicite : les cumuls par heure de contrats négociés
ne sont pas une chaîne complète ni ses compteurs journaliers. Les features
de volume/prix sont possibles ; les features de surface IV/greeks/OI sur
toute l'année ne sont pas justifiées avec les sources testées. Les sources
récentes enrichies et les archives anciennes ne doivent pas être fusionnées
en cachant une rupture de couverture.

## Qualification avant autorisation

Le compte annonce cinq créations d'exports par heure et deux requêtes
simultanées, 15 Gio/semaine, 50 Gio/mois, 200 appels/minute et au plus
5 000 lignes par page REST. La première qualification a consommé trois
créations : une réponse de création 201/202 refusée par le validateur GET
avant enregistrement du job, puis les deux jobs enregistrés H1 et tick.
Le script gère désormais les statuts de création distinctement des GET.

Une archive annuelle par sous-jacent disponible représente **141 exports**,
donc **29 lots horaires**, environ 28–29 heures au minimum selon le créneau
de départ, hors délais de construction et transferts. Le petit échantillon
AAPL ne suffit pas à garantir la taille annuelle des 141 exports. Après
accord, la file de collecte prix/volume est lancée, sans contournement du
quota ni export global des 3 186 sous-jacents. Pas de pricing IV/greeks
reconstruit, sélection de strikes/contrats ou complétion rétrospective implicite.

## Artefacts et reproduction

Destination : `data/external/lse/us-options-20251014-20261014/qualification`.
Les requêtes bornées, heures de réception, réponses et hashes sont conservés
dans les JSON ; les deux binaires Parquet sont dans le `RawStore` immutable
PFE sous `raw/`. Aucun secret, header d'authentification ou valeur de `.env`
n'est enregistré. L'OHLCV et ses features existants ne sont pas modifiés.

Le module local [qualification](../../../../scripts/pfe/options/download_us_options_pfe.py)
réutilise le checkout PFE et le runtime isolé, sans modifier PFE ni le venv
d'entraînement. Relire les probes déjà enregistrées :

```powershell
.\.cache\pfe-hourly-venv\Scripts\python.exe -u scripts/pfe/options/download_us_options_pfe.py --stage qualify
```

Inspecter un pilote d'archive enregistré, sans créer de nouveau job tant
que son ticket existe et que le fournisseur le conserve :

```powershell
.\.cache\pfe-hourly-venv\Scripts\python.exe -u scripts/pfe/options/download_us_options_pfe.py --stage archive-probe --probe-timeframe 1h
.\.cache\pfe-hourly-venv\Scripts\python.exe -u scripts/pfe/options/download_us_options_pfe.py --stage archive-probe --probe-timeframe tick
```

Ces commandes de qualification ne lancent **pas** les exports annuels ni les features.
La disparition/expiration d'un job ne justifie pas une recréation automatique.

Sources : métadonnées et réponses locales authentifiées, [SDK LSE : options](https://github.com/londonstrategicedge/lse-data#options),
[mécanique d'export](https://github.com/londonstrategicedge/lse-data/blob/main/lse/vault.py),
[contrat options PFE figé](https://github.com/loic-mmt/PFE/blob/c300737e35f9fe7e4d2b5449e803f87270f1f8cf/docs/options.md).
