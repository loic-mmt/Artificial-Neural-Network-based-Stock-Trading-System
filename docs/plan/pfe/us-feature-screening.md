# Filtrage PFE hourly : coût borné, cible cinq observations

## Contrat

Cible choisie : rendement simple `close[t+5]/close[t]-1`, cinq **bougies
observées** et non cinq heures civiles. Disponibilité à la clôture structurelle
de la cinquième bougie suivante. C'est une cible de diagnostic, pas un PnL
exécutable à la clôture déjà utilisée pour les features. Le benchmark devra
figer entrée, délai, sortie et coûts séparément.

Les 3 508 colonnes non entièrement vides de l'inventaire annuel ne sont pas une
sélection TRAIN. Le programme repart des **3 570 candidates**, protège les
148 masques et réapprend les exclusions dans chaque TRAIN. Il ne modifie aucun
ancien Parquet, recette PFE ou benchmark.

Les données ne sont pas certifiées historiquement point-in-time : l'option
explicite `--exploratory-non-pit` est obligatoire. Le filtrage n'améliore pas leur
qualification temporelle. Options : 29 mesures prix/volume et 36 transformations ;
pas de Greeks, IV, open interest ni bid/ask historique qualifié.

## Ordre et budget

1. Vérifier les empreintes enregistrées des 16 blocs actuels et des cours sources.
   Exclure les anciennes versions, les paires/arêtes et les contreparties du
   tableau de features par action : leurs dimensions restent séparées.
2. Réserver `[2026-07-14, 2026-10-14)` comme holdout proposé ; ne lire les valeurs
   de travail que dans `[2025-10-14, 2026-07-14)`. Si ce holdout a déjà servi à
   choisir des modèles, ne pas le présenter comme une évaluation indépendante.
3. Trois folds externes à TRAIN croissant ; validation interne = derniers 20 %
   de chaque TRAIN. Purger les cibles qui ne sont pas encore arrivées à maturité
   à chaque frontière. Ne jamais choisir des colonnes sur les validations externes.
4. Une lecture par bloc/ticker ; profils exacts min/max/comptes dans chaque TRAIN
   interne. Retirer les colonnes vides ou constantes parmi leurs valeurs connues.
   Masques séparés conservés ; pas de seuil NaN universel ou de classement par
   variance brute. Une variable rare non constante reste candidate.
5. Cache borné : au plus 40 000 lignes float32, échantillonnage de coupes
   transversales complètes à des dates stratifiées. Pas de séquences déroulées,
   pas de matrice annuelle dense ni de GPU. Deux threads BLAS par défaut.
6. Corrélations Pearson **et** Spearman >= 0,98 en valeur absolue, par bloc/famille,
   au moins 128 observations communes et même masque d'observation échantillonné.
   Représentant : couverture TRAIN puis nom déterministe. Ce sont des redondances
   approximatives sur échantillon, pas des doublons exacts démontrés sur toute la
   série. Les familles différentes et disponibilités différentes restent séparées.
7. OLS univariées vectorisées, ajustées sur TRAIN uniquement ; R² sur validation
   interne et skill par rapport à la moyenne TRAIN. Une cellule manquante prédit
   cette moyenne, pour comparer toutes les colonnes sur les mêmes lignes.
   R² négatif autorisé. **Aucune exclusion automatique selon ce score** : il ne
   capture pas les interactions non linéaires, temporelles ou de voisinage.
8. Audit à budget fixe : un ElasticNet et un boosting peu profond, à l'intérieur
   de chaque TRAIN externe. Six ajustements au total : trois folds et deux
   modèles, pas trois seeds et pas de grille à ce stade. ElasticNet : 100
   itérations maximum ; boosting : 40 arbres, sept feuilles et profondeur trois.
   Vérifier leurs gains hors échantillon, puis la sensibilité à des groupes
   neutralisés à leur moyenne TRAIN. C'est un stress test, pas une importance
   causale ni une justification suffisante de suppression. Pas de SHAP exhaustif,
   RFE, réseau par feature ni recherche exhaustive de sous-ensembles.
9. Comparer ensuite les budgets **256/512/1 024**, action + contexte ensemble,
   avec l'étape modulaire décrite plus bas. Ne pas envoyer directement les
   quelque 2 700 survivantes à chacun des réseaux.
10. Tout le sous-ensemble finalement retenu entre dans GRU/GNN/fusion ; pas de
   second top-32 implicite. Configuration ancienne/nouvelle appariée, trois folds
   et trois seeds : 54 évaluations finales. Architecture/capacité et qualification
   des entrées restent des étapes distinctes.

Les premières étapes ne garantissent ni un nombre final de colonnes, ni un gain
de trading, ni un temps machine précis. Le coût est borné par la taille du cache,
les familles, les folds et les itérations des petits modèles ; pas par le nombre
de combinaisons possibles des features. Une sélection supervisée dépendante d'un
seul substitut ne suffit pas à éliminer une variable utile au GNN ou au GRU.

## Commande et sorties de la première passe

```powershell
.\.venv\Scripts\python.exe scripts\training\screen_pfe_features.py --horizon 5 --exploratory-non-pit --resume
.\.venv\Scripts\python.exe scripts\training\audit_pfe_proxies.py
```

Destination : `artifacts/feature-selection/pfe-hourly-h5-v2/`.

La prépasse locale v1 reste conservée avec son source archivé : sa dernière
frontière descriptive externe dépassait d'une heure la borne du holdout.
Elle n'avait lu ni utilisé de valeurs de ce holdout pour sélectionner. V2
borne aussi ce calendrier descriptif à la fin de développement ; ne pas
réutiliser le calendrier v1 pour construire un benchmark.

- `recipe.json` : sources enregistrées, code, budget, cible, dates et versions.
- `columns.json` : candidates et masques protégés, sans exclusion issue des
  profils annuels exploratoires.
- `values.npy`, `sample_keys.parquet`, `train_profiles.npz` : cache borné et
  profils TRAIN par fold ; jamais un jeu de séquences pour le réseau.
- `fold-*.json` : sélection et raisons, frontières temporelles et comptes.
- `fold-*-scores.parquet/.csv` : R² et skill de validation interne par feature.
- `report.json`, `complete.json` : synthèse et empreintes des sorties.

Reprise : vérifier les sources et sorties ; aucun recalcul du cache complet si
les entrées sont inchangées. Aucun téléchargement, entraînement GRU/GNN, score
FinBERT ou modification des recettes sources n'est lancé par ce programme.

Le classement univarié est un diagnostic, pas le résultat d'un benchmark
financier. Les listes par fold ne sont pas fusionnées avec les validations
externes : chaque fold garde son propre sélecteur appris sans son futur.

L'audit ajoute `proxy-audit-robust-v2/report.json`, `linear_coefficients.csv` et
`group_neutralizations.csv`. Il vérifie les empreintes du cache et reprend sans
réajustement lorsque les sorties, le code et la source sont identiques. Les NaN
ne sont imputés que pour ces petits substituts ; les Parquets sources et leurs
masques ne sont pas changés. Aucun zéro de coefficient ne supprime automatiquement
une colonne de la sélection destinée aux réseaux.

Les substituts bornent les z-scores à ±12, identiquement sur TRAIN/validation,
sans apprendre la borne sur validation. Ce choix ne modifie pas les features
sources et n'est pas encore une prescription de prétraitement pour les réseaux.
Le premier audit non borné, conservé dans `proxy-audit/` avec son source, a montré
une extrapolation linéaire inexploitable : l'erreur relative de volume H1 était
quasi nulle sur TRAIN puis atteignait des valeurs importantes sur validation ;
certains coefficients PACF présentaient également des valeurs extrêmes. Ce
constat appelle une qualification numérique, pas une suppression fondée sur le
R² géant négatif de ce premier substitut.

## Première exécution locale — 18 octobre 2026

Première passe conservatrice terminée en **191,11 secondes écoulées, sans GPU**,
sur un cache de
**36 628 × 3 570** valeurs float32, **523 047 968 octets**. Les 148 masques
restent séparés ; aucun top-K ou rejet selon le score cible n'est appliqué.

| Fold | Candidates | Vides TRAIN | Constantes observées TRAIN | Redondances échantillonnées | Conservées |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 3 570 | 76 | 215 | 577 | **2 702** |
| 1 | 3 570 | 71 | 211 | 577 | **2 711** |
| 2 | 3 570 | 71 | 210 | 566 | **2 723** |

Les différences entre folds sont attendues : les mêmes colonnes ne sont pas
observées ou variables dans tous les TRAIN. Parmi les conservées, 12/12/10
ont trop peu d'observations échantillonnées pour conclure à une redondance ;
elles ne sont pas supprimées pour cette seule raison.

Audit robuste : **six ajustements en 36,07 secondes**, sans avertissement de convergence.
Ces hyperparamètres fixes servent à une vérification rapide, pas à rechercher
le meilleur résultat possible. Scores sur validations **internes**, pas test
final ni validations externes du futur benchmark :

| Fold | R² ElasticNet | R² boosting peu profond |
| --- | ---: | ---: |
| 0 | -0,0980 | -0,1395 |
| 1 | -1,2550 | +0,0071 |
| 2 | -0,7448 | -0,0450 |

La borne de normalisation du second audit a été choisie après le diagnostic
d'instabilité sur la validation interne du premier audit. Cette validation a
donc été réutilisée pour le développement : les scores ne constituent pas une
nouvelle évaluation indépendante. Aucun test ou fold externe n'a servi à ce choix.

Pas de gain prédictif stable démontré par ces substituts. Ce résultat ne prouve
ni l'inutilité de chaque feature, ni celle des interactions temporelles/GNN.
Il ne justifie pas de supprimer toutes les colonnes dont un coefficient
ElasticNet est nul, ou dont le R² marginal est négatif. Les neutralisations de
groupes restent des diagnostics de modèle, pas une mesure de causalité.

Les listes conservées sont une **première réduction non supervisée**, pas une
promesse de performance ou une sélection finale de quelques dizaines de
variables. Le raccordement des nouvelles listes/masques aux trois architectures,
le contrôle du prétraitement numérique et le choix d'une réduction supervisée
éventuelle restent à valider avant les 54 évaluations. Aucun benchmark GRU/GNN
réel n'a été lancé dans cette étape.

## Deuxième passe — budgets 256/512/1 024

Cette étape réutilise le cache vérifié de la première passe, sans modifier ses
sources, recettes, scores ou sélections. Aucun téléchargement, recalcul annuel,
FinBERT, GPU ou entraînement GRU/GNN/fusion. Budget = **features d'action +
contexte marché**, et non un budget par branche. Les masques restent protégés à
part ; paires, arêtes et contreparties ne sont pas aplaties dans ces colonnes.

### Sélection par TRAIN interne

1. Repartir des survivantes non supervisées de chaque fold. Les anciens scores
   R² de validation et les importances des substituts ne servent **pas** à classer
   les colonnes.
2. Découper le TRAIN interne en trois périodes chronologiques, en purgeant aussi
   les cibles qui traversent leurs frontières. Pour chaque colonne et période :
   corrélation absolue avec la cible et effet non linéaire par cinq classes de
   quantiles. Le maximum des deux devient un rang relatif. Score de stabilité =
   médiane des rangs percentiles − 0,25 × leur écart-type. La correction de
   complexité du score par classes est heuristique : ni test de significativité,
   ni hypothèse d'indépendance des rendements chevauchants.
3. Redondance inter-familles : Pearson **et** Spearman absolus ≥ 0,98, signe
   stable dans les deux moitiés chronologiques du TRAIN. Échantillon borné à
   4 096 lignes et au moins 128 observations au total. Ne comparer que des
   colonnes de même rôle action/contexte et même disponibilité observée ; ne
   pas imputer pour conclure à une redondance. Les cas trop rares restent
   candidats. C'est un filtre approximatif, pas une identité de formule.
4. Construire un ordre unique par files de familles : priorité proportionnelle
   à la racine du nombre de survivantes par bloc/famille, pertinence à l'intérieur
   de chaque famille. Ce compromis diversité/pertinence est une règle explicite,
   pas un optimum appris. Préfixes imbriqués : **256 ⊂ 512 ⊂ 1 024**. Ne jamais
   compléter artificiellement un budget irréalisable avec des colonnes rejetées.

### Comparaison rapide et choix

Trois folds × trois budgets × deux substituts = **18 ajustements CPU maximum**.
Mêmes ElasticNet et boosting bornés que l'audit robuste ; une seule initialisation
déterministe, pas de nouvelle grille de profondeur. Imputation, normalisation
et normalisation de la cible apprises uniquement sur TRAIN interne ; borne
z-score ±12 identique pour tous les budgets, non imposée aux futurs réseaux.

Pour **chaque fold séparément**, comparer la moyenne du skill de validation
interne des deux substituts par rapport à la moyenne TRAIN. Retenir le plus
petit budget à moins de **0,002** du meilleur skill moyen. Cette tolérance fixe
n'est pas un intervalle de confiance. Sans gain moyen positif, ou en présence
d'un avertissement de convergence, le choix reste explicitement **provisoire**.
Un gain moyen positif ne démontre ni un gain de chaque substitut, ni un gain
neuronal. Les validations réutilisées restent des données de développement.

Ne pas choisir un budget global avec les trois validations puis le réappliquer
au premier fold : cela utiliserait son futur. Les recommandations et les listes
sont propres à chaque fold. Aucun sous-ensemble optimal ou gain financier n'est
garanti. Les variables peu utiles aux substituts peuvent encore aider les
interactions temporelles ou relationnelles.

### Commande

Depuis la racine, PowerShell, une seule ligne :

```powershell
.\.venv\Scripts\python.exe scripts\training\compare_pfe_feature_budgets.py --budgets 256 512 1024 --exploratory-non-pit --resume
```

Ajouter `--dry-run` pour vérifier les entrées sans écrire ; `--stage select`
pour produire seulement les listes, sans ajuster les substituts. La commande
normale reprend ensuite ces listes sans les recalculer. Deux threads par défaut.

Destination indépendante :
`artifacts/feature-selection/pfe-hourly-h5-budgets-v1/`.

- `recipe.json` : cache source, code, environnement, paramètres et périmètre.
- `fold-N/ranking.csv` : scores TRAIN, raisons, représentants et appartenance
  aux budgets.
- `fold-N/selection-K.json/.csv` : **noms exacts**, ordre, groupes, rôles
  action/contexte, masques séparés et frontières temporelles.
- `fold-N/fit-K-*.json` et reçus : un résultat par ajustement ; interruption
  récupérable à cette granularité. Un ajustement interrompu doit être refait.
- `report.json/.md`, `metrics.csv` : comparaison et recommandations par fold,
  temps de calcul, mémoire des tableaux et pic RAM du processus. Ce dernier est
  un maximum depuis le lancement, pas la mémoire propre à chaque ajustement.
- `kept-features.md` : listes lisibles des colonnes proposées par fold.
- `complete.json` : empreintes des sorties. Reprise complète = **zéro ajustement**.

Sources et résultats sont vérifiés par empreinte. Refuser une reprise si cache,
code, configuration ou sorties enregistrées changent ; utiliser une autre
destination dans ce cas. Un verrou empêche deux exécutions concurrentes dans le
même dossier.

### Raccordement ultérieur aux réseaux

Le chargeur public `trading_system.training.feature_selection.load_selection`
renvoie les noms et les rôles d'une sélection vérifiée. Fournir `fold`,
`allow_non_pit=True` et la frontière `expected_outer_train_end` du benchmark ;
`budget=None` charge la recommandation du fold, sinon demander 256, 512 ou 1 024.
Le chargeur n'entraîne rien et ne qualifie pas les données historiquement PIT.

Les adaptateurs annuels → séquences GRU, graphes GNN et fusion restent une étape
distincte : ne pas entraîner sur le petit cache diagnostique ni appliquer un
second top-32 caché. Garder le même calendrier, univers, exécution, coûts et
capacité contrôlée entre référence et nouvelles features. Pour un budget choisi
localement : trois architectures × deux conditions × trois folds × trois seeds
= **54 évaluations finales**. Tester aussi les trois budgets neuronaux porterait
ce total à **108**, référence comprise. Ni l'un ni l'autre n'est lancé ici.

### Exécution locale — 18 octobre 2026

Réduction inter-familles : **2 586 / 2 591 / 2 610** survivantes selon le fold,
soit 116/120/113 redondances supplémentaires retirées. Tous les budgets sont
réalisables. Sélection exclusivement dans les TRAIN internes ; mêmes trois
validations de développement que précédemment, pas une nouvelle évaluation
indépendante.

| Fold | Budget total | Action | Contexte | R² ElasticNet | R² boosting |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 256 | 213 | 43 | -0,23279 | -0,25698 |
| 0 | 512 | 426 | 86 | -0,10791 | -0,21969 |
| 0 | 1 024 | 857 | 167 | -0,07494 | -0,22197 |
| 1 | 256 | 213 | 43 | -0,01222 | -0,02607 |
| 1 | 512 | 425 | 87 | -0,08914 | -0,01824 |
| 1 | 1 024 | 857 | 167 | -2,90276 | -0,01993 |
| 2 | 256 | 211 | 45 | -0,04158 | -0,01746 |
| 2 | 512 | 422 | 90 | -0,09174 | -0,03034 |
| 2 | 1 024 | 852 | 172 | -0,57050 | -0,01612 |

La règle fixe propose **1 024 / 256 / 256** pour les folds 0/1/2. Skills moyens
correspondants : **−0,14047 / −0,01910 / −0,02879**. Tous sont négatifs ; statut
`provisional_no_reliable_proxy_gain` pour les trois propositions. Aucun gain
positif démontré, même par rapport à la moyenne TRAIN. Pas d'avertissement de
convergence. Une augmentation du budget n'améliore pas systématiquement les
substituts ; cela ne démontre pas que les mêmes colonnes sont inutiles au GRU,
au GNN ou à leur fusion.

Les 18 ajustements représentent **15,81 secondes cumulées** mesurées autour de
fit + prédiction. La dernière reprise complète a duré 20,64 secondes, **hors
sélection déjà enregistrée** et hors vérification initiale du cache. Elle ne
représente donc pas le temps total depuis le premier lancement. Pic RAM du
processus de reprise : environ 1 271 Mio ; aucun GPU utilisé. Le bac à sable
Windows a bloqué les canaux de threads de scikit-learn au premier essai ; la
reprise hors bac à sable a conservé les sélections et le premier ajustement.
Reprise finale vérifiée : **zéro réajustement**.

Les noms exacts pour chaque budget sont dans `fold-N/selection-K.csv/.json` ;
les propositions par fold sont rassemblées dans
[`kept-features.md`](../../../artifacts/feature-selection/pfe-hourly-h5-budgets-v1/kept-features.md).
Les anciennes étapes, le cache et l'audit robuste sont inchangés.
