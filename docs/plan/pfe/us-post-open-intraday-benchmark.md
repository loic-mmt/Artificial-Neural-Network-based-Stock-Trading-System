# US post-open : anciennes features daily, nouvelles features H1

Implémentation du 19 octobre 2026. Aucun score du benchmark complet n'est encore
disponible. Cette fiche distingue le contrat, la préparation et le lancement.
Les anciens runners, recettes PFE et résultats restent inchangés.

## Contrat validé

- Une décision par action et séance, **juste après l'ouverture régulière**.
  `open_gap = open(J) / close(J−1) − 1`, manquant les jours de split identifiés.
- **60 séances** de contexte, et non 60 bougies. La séquence H1 conserve les
  horaires étendus déjà collectés ; seuls les H1 structurellement clôturés avant
  la décision sont disponibles. Aucune bougie de 09:00–10:00 achevée n'entre à
  09:30. Ni high, low, close ou volume de la première minute ne sont des inputs.
- Le gap courant est une entrée séparée après le pooling GRU. Il n'est jamais
  recopié dans les observations antérieures.
- Deux conditions appariées : **31 features daily + gap = 32**, contre
  **1 023 features H1/contexte + gap = 1 024**. Masques séparés, pas de second
  top-32 implicite. Action et contexte partagent le budget de 1 024.
- Même univers, prix, partitions, labels, coûts et capacité cachée pour chaque
  condition. Le passage daily → H1 et l'ajout des features changent ensemble :
  ce n'est pas une isolation de leur effet individuel.

## Prix communs : correction issue de l'audit

Le premier audit strict a trouvé des minutes exactes d'ouverture manquantes
sur plusieurs dizaines d'actions et de nombreuses minutes de clôture manquantes.
AAPL, par exemple, a un open minute le 30 avril 2026 mais pas de bar 15:59.
Exclure rétrospectivement ces actions ou inventer des quotes serait incorrect.

Choix confirmé par l'utilisateur : **prix, ajustements, targets et open_gap du
daily historique commun** dans `data/processed/mt5_stocks_us_daily_clean.parquet`.
Il couvre tout le développement jusqu'au 14 juillet 2026. Les H1 LSE sont les
nouvelles observations ; les minutes LSE servent au diagnostic d'exécution.
Les facteurs `adj_close / close` restent réservés aux targets/rendements,
jamais fournis comme information de l'ouverture J.

Le prix de la minute suivante est une sensibilité sur décisions gelées,
**croisant aussi deux fournisseurs** : pas une mesure pure de slippage ou de
latence. S'il manque une quote exacte, cette sensibilité est indisponible,
sans remplissage. `minute-price-audit.json` conserve les trous et écarts de prix.
Sur les 26 226 lignes action/séance du développement retenu : 49 opens minute,
2 076 clôtures minute et 886 opens de minute suivante manquent. L'écart absolu
médian entre open minute LSE et open daily historique est de 5,72 bps ; ce
diagnostic ne corrige ni ne remplace les prix de la source historique commune.

Le mode optionnel `price_source="minute_strict"` conserve un refus explicite
des quotes internes manquantes et des discontinuités de split non qualifiées.
Ce n'est pas le mode du benchmark courant.

## Architectures

| Modèle | Configuration |
| --- | --- |
| GRU | Deux couches, largeur 32, attention, tête linéaire, dropout inter-couches 0,5, weight decay 0,001. |
| GNN | GCN documenté, largeur 32, une couche, dropout nul, weight decay 0,00001 ; snapshot du matin, pas nouvel encodeur temporel. |
| Fusion | Concaténation des représentations des deux encodeurs gelés, normalisation TRAIN puis petite tête linéaire à trois sorties. |

Deux couches est le maximum trouvé dans la [régularisation GRU](../../benchmarks/learning/16-gru-regularization.md),
pas la profondeur historiquement gagnante. Le rapport de cette ancienne grille
n'est pas présent dans les artifacts locaux : la provenance est documentaire,
sans prétendre recharger un checkpoint absent. Le pooling attention est conservé
de la référence GRU plus récente. Les 32 unités cachées ne sont pas 32 features.

Le [GNN résiduel retenu](../../benchmarks/gnn/us-feature-gate-interaction.md)
reste un challenger, pas un alpha relationnel confirmé. Graphe top-k résiduel :
252 séances, cinq voisins, poids absolus, recalcul toutes les 20 séances.
Régression sur SPY et l'ETF sectoriel, uniquement jusqu'à la clôture de J−1.
Les snapshots et leur vraie provenance sont partagés entre toutes les tâches.
Pas de gate Transformer, branche sentiment ni nouveaux états S3.

La fusion dépend exactement des checkpoints du même fold, seed, condition et
objectif. Ses représentations sont extraites en mode évaluation et vérifiées
par empreinte. Aucun gradient ne peut modifier les encodeurs parentaux ; ce
test n'est pas une fusion réentraînée de bout en bout.

## Targets et entraînement

Les deux objectifs restent séparés, sans nouvelle loss hybride :

- **Cross-entropy pondérée** sur `volatility_position` post-open : horizon dix
  séances, volatilité vingt achevée à J−1, seuils Long/Short 1/1,5, sortie 0,25,
  maintien minimal des labels cinq séances, coût de label cinq bps. Le builder
  historique est réutilisé. Un futur incomplet reste inconnu, pas un vrai Flat.
- **Financière PnL/Sharpe**, poids PnL 0,25, échelle PnL et epsilon Sharpe
  `1e-4`, annualisation 252 : rendement open J → open J+1. Le trainer financier
  ne lit pas les classes pour sa loss. La sélection commune des features est,
  elle, explicitement supervisée par les classes du matin.

`Sell/Hold/Buy` signifie ici **Short/Flat/Long**, pas une instruction Hold de
conserver la position précédente. Aucun stop ou maintien minimal d'exécution
n'est ajouté par les paramètres des labels. Positions continues
`P(Buy)−P(Sell)` entraînées ; signe et argmax sont des décodages secondaires
des mêmes probabilités, sans refit. Les scores financiers ne sont pas des
probabilités calibrées revendiquées.

Allocation fixe `q/N`, sans redistribution entre seuls actifs actifs ; cinq bps
par changement de position et liquidation en fin de partition. La loss voit
le portefeuille chronologique complet. Deux passes bornées en mémoire,
poids figés entre les passes, une seule update AdamW par époque. Le dropout
inter-couches est explicite, pour être rejouable aussi sur CUDA ; l'égalité
des positions entre les deux passes financières est vérifiée avant le gradient.

Budget de 300 époques maximum, patience vingt, checkpoint choisi sur loss
inner uniquement. Changer le budget d'époques n'est pas une reprise compatible.
Les résultats smoke à une époque ne peuvent pas être repris comme vrais fits.

## Sélection matin et calendrier

Les anciennes listes H1 à cible cinq bougies sont conservées mais **non reprises
comme sélection du nouveau benchmark**. Nouvelle passe par fold :

1. As-of des blocs PFE à l'ouverture, sans bougie inachevée ; aucune statistique
   annuelle n'est utilisée comme filtre TRAIN.
2. Exclusions vides/constantes sur les lignes TRAIN à labels connus.
3. Trois périodes chronologiques, purge des maturités internes et associations
   one-vs-rest de chacune des trois classes. Moyenne de leurs scores de stabilité.
4. Filtre Pearson/Spearman inter-familles, disponibilité et rôle compatibles.
5. Diversité des familles puis 1 023 survivantes + gap réservé. Refus si le budget
   n'est pas réalisable, jamais de remplissage avec des colonnes rejetées.

Le témoin daily réutilise les familles `technical,market,sector`, couverture
TRAIN, sélection non supervisée par variance et corrélation 0,95 de l'ancien
runner. Les imputations et normalisations du nouvel adaptateur sont ajustées
sur le contexte TRAIN seulement, avec z-score borné à ±12. Ce n'est pas une
reproduction bit à bit de tous les prétraitements des anciens runs daily.

Développement `[2025-10-14, 2026-07-14)`. Holdout
`[2026-07-14, 2026-10-14)` fermé : aucune valeur de ce holdout ne sert à la
sélection, normalisation ou loss. Les SHA des fichiers sources complets peuvent
être vérifiés sans utiliser leurs valeurs hors développement.

Trois folds expansifs, inner 20 %, gap cinq séances de part et d'autre de
l'inner, purge par dépendance réelle des targets. Les nouvelles frontières
sont des séances, pas celles de l'ancien diagnostic H1.

L'éligibilité est figée sur le premier TRAIN et l'amorçage requis. Audit local :
**141 actions** ; HON exclue car son historique H1 commence en juin 2026.
Aucune exclusion selon performance ou trou découvert dans OUTER. L'amorçage H1
commence en juillet 2025 : les features OHLCV nécessaires sont recalculées hors
ligne dans le runtime PFE figé. Les sidecars antérieurs inexistants, notamment
options, restent inconnus ; aucune valeur future n'est propagée vers le passé.
Les calculs PFE utilisent des préfixes d'amorçage bornés, comme les recettes
annuelles existantes ; ils ne reconstruisent pas un état cumulatif depuis
l'origine des cotations. Cette limite concerne notamment les indicateurs
cumulatifs et la jonction entre amorçage et features annuelles gelées.

## Coût, fichiers et reprise

Trois architectures × deux conditions × deux objectifs × trois folds × trois
seeds 1/7/19 = **108 configurations : 72 fits de branches, 36 petites têtes**.
Les deux modèles de base ne sont pas recalculés pour entraîner une fusion.
Un contrôle identité supplémentaire n'est pas dans ce budget : sans lui, aucun
gain ne sera attribué causalement aux arêtes GNN.

Séparation modulaire :

- `data/post_open_intraday/` : sources, calendrier, as-of, store et graphes.
- `training/feature_selection/` : primitives de classement/réduction réutilisées.
- `models/post_open_intraday.py` : adaptateurs GRU/GCN et tête de fusion.
- `training/post_open_intraday/` : loss globale, gradients et reprise d'époque.
- `experiments/post_open_intraday/` : préparation, dépendances et reporting.
- `pipelines/post_open_intraday.py` et `scripts/training/` : interface CLI.

Destination : `artifacts/comparisons/us-post-open-intraday/`.
`prepared/` contient les prix, graphes, labels, sélections et normalisations par
fold, puis des tableaux float32 memory-mapped. Les colonnes globales sont
stockées une fois, sans duplication par ticker. Les fenêtres de soixante séances
ne sont jamais toutes matérialisées ; `asset_batch=8` borne les blocs GRU.
Le GNN ne lit et ne normalise que la dernière observation connue, pas toute
la fenêtre GRU. Les colonnes d'action suivent le dernier bar connu du ticker ;
les colonnes globales du snapshot sont interrogées à l'heure de décision,
indépendamment de sa liquidité pré-market. Un snapshot vieux de plus de quatre
jours reste inconnu, comme lors de la sélection. Les lignes historiques GRU
conservent leur alignement temporel d'origine. Un sidecar optionnel absent,
comme les options de BRK-B, reste
inconnu ; son absence n'exclut pas l'action de l'univers commun.
`feature-summary.json` et `fold-N/selection.json` donnent les noms et groupes.

Les étapes audit, baseline, observations du matin, sélections par fold et store
ont des reçus SHA indépendants. Une reprise refuse un code/config/source/sortie
enregistrée modifié. Les anciens artifacts ne sont ni corrigés ni réécrits.
La recette de préparation v2 inclut le registre résolu complet (colonnes,
familles, rôles action/global et masques) et l'empreinte du code du registre.
Un ancien cache ne peut pas être silencieusement resigné après une correction.

`jobs/fold-N/seed-S/condition/objectif/modèle/` contient modèle, représentations,
prédictions, positions, trajectoires et métriques. Les checkpoints atomiques
conservent modèle courant, meilleur modèle, AdamW, patience, historique et RNG.
Deux dernières générations sont conservées ; seules les générations obsolètes
créées par ce job sont supprimées. Après Ctrl+C, l'époque inachevée est refaite,
pas tout l'entraînement. Un verrou refuse deux writers dans la même destination.

## Commandes PowerShell

Depuis la racine, environnement trading habituel. Aucun nouveau téléchargement.
Le runtime `.cache/pfe-hourly-venv` sert seulement au calendrier et à l'amorçage PFE.

Lancer ou reprendre préparation + benchmark complet :

```powershell
.\.venv\Scripts\python.exe -u scripts\training\run_post_open_intraday_benchmark.py --device cuda --exploratory-non-pit --resume
```

Vérifier la grille sans lire les données ni entraîner :

```powershell
.\.venv\Scripts\python.exe scripts\training\run_post_open_intraday_benchmark.py --dry-run
```

Préparation seule : même commande principale avec `--stage prepare`.
Audit seul : `--stage audit`. Reporting seul : `--stage report`.
Le reporting lit les recettes sauvegardées et vérifie les sorties, sans
préparation, entraînement, reconfiguration de recette ni résolution CUDA.
Il peut donc lire sur CPU un run entraîné sur un autre GPU. Un rapport terminé
est renvoyé sans réécriture de son reçu de complétion.

Test technique à une époque, **dans `smoke/` séparé**, sans réutilisation comme
performance du vrai benchmark :

```powershell
.\.venv\Scripts\python.exe -u scripts\training\run_post_open_intraday_benchmark.py --stage smoke --max-tasks 7 --device cuda --exploratory-non-pit --resume
```

`--max-tasks N` arrête après N **nouvelles** tâches terminées ; les tâches déjà
complètes ne comptent pas dans ce quota. Sans ce paramètre, le smoke ne traite
que fold 0 / seed 1, soit douze tâches à une époque. Ne pas changer la recette
pour poursuivre un run : choisir une nouvelle destination si nécessaire.

Pour réutiliser l'amorçage d'une autre préparation : ajouter une fois
`--reuse-warmup-from chemin/vers/prepared/warmup`. Dates, noms de colonnes,
sources brutes, code du calcul PFE, reçus et octets doivent correspondre.
Le runtime PFE est également revérifié. L'origine est conservée dans les
nouveaux reçus ; aucune ancienne sélection, normalisation ou poids n'est adopté.

## Vérification technique locale

- 625 tests CPU passent, plus le contrôle CUDA séparé : contrat, sélection,
  reprise, fusion, reporting CPU et chemins de la
  documentation. Les tests historiques des labels et losses passent également.
  Le test Windows `spawn` passe hors sandbox ; les pipes y étaient bloqués par
  `WinError 5`, sans modification du code pour contourner ce contrôle.
- Reprise CPU après interruption : mêmes poids que l'exécution continue, pour
  les deux objectifs. Artefact altéré ou recette différente : reprise refusée.
- CUDA : dropout financier rejoué à l'identique, y compris sur un bloc
  synthétique de huit actions × 960 observations × 1 023 colonnes, plus gap.
  Ce contrôle n'est ni une mesure de performance prédictive ni un run complet.
- Sélections réelles : 1 024 entrées dans chacun des trois folds, dont le gap,
  contre 32 pour les témoins daily. Les options et leurs transformations sont
  sélectionnées dans les trois folds, ainsi que macro, SEC et features de graphe.
- Préparation réelle terminée : 141 actions, trois folds, **3,346 Gio** sous
  `prepared/`, hors archives de diagnostic conservées dans `.cache/`. Le store
  mutualise l'union des listes : 1 233 colonnes d'action et 249 globales ; chaque
  modèle ne lit que la sélection de son fold, soit 1 023 historiques + gap.
- Batchs réels validés sur CUDA pour les deux conditions et les trois modèles :
  GRU daily `8 × 60 × 31`, GRU H1 `8 × 965 × 1 023`, snapshots GNN
  `141 × 32` et `141 × 1 024`, puis concaténation des représentations pour les
  têtes de fusion. Gradients finis, dropout rejouable, aucun poids de benchmark
  sauvegardé par ces contrôles. Le benchmark complet n'est pas lancé.

Correctif après audit du 19 octobre : contexte global GNN remis à l'heure de
décision, recette v2 et reporting indépendant du matériel. Contrôle sur
26 226 observations et les trois listes de 1 023 colonnes : aucun désaccord
de contexte global avec la matrice du matin, contre 2 918 observations par
liste avant correction. Aucune cellule propre aux actions n'a été changée.
Les dix lignes d'OHLCV d'amorçage du premier jour, absentes des anciennes
tables annuelles mais calculées causalement dans le store, restent un cas
attendu distinct. L'ancien cache non entraîné est conservé dans
`.cache/post-open-intraday-before-context-fix/` ; la préparation corrigée
réutilise les 141 amorçages vérifiés, sans reprendre de modèle ou sélection.

## Lecture des futurs résultats

`report.json/.md`, `results.csv`, `summary.csv` et
`paired-new-minus-old.csv` distinguent complétude et performance. Les rapports
partiels restent explicitement partiels. Rendement, Sharpe, drawdown, exposition,
turnover, contributions de coûts et classification se lisent par fold/seed.
Always-long et cash partagent calendrier, allocation et coûts.

Neuf couples fold/seed ne sont pas neuf périodes indépendantes. L'univers,
les secteurs et plusieurs sidecars ne sont pas historiquement PIT certifiés :
`--exploratory-non-pit` reste obligatoire. Une avance sur ce développement ne
constitue pas une validation de déploiement ; aucun gagnant final n'est promu
automatiquement et aucun holdout n'est ouvert par le runner.
