# Entrées PFE

Commandes regroupées par domaine ; arguments identiques aux commandes historiques.
Utiliser l'environnement PFE déjà préparé, depuis la racine du dépôt.

```powershell
.\.cache\pfe-hourly-venv\Scripts\python.exe scripts\pfe\run_us_pfe_completion.py --help
.\.cache\pfe-hourly-venv\Scripts\python.exe scripts\pfe\news\review_us_news_remaining.py --help
```

| Dossier | Usage |
| --- | --- |
| `ohlcv/` | Collecte hourly/minute, features OHLCV et corporate actions |
| `options/` | Collecte, reprise, features et suivi des transformations options |
| `context/` | Macro, SEC, marché, cross-section, régressions et calendrier |
| `graph/` | Classifications, faits économiques, contreparties et graphes |
| `news/` | Collecte, préparation, revue et publication des news |
| Racine | Orchestration commune, validation et compilation native |

Liste exhaustive : [layout.json](layout.json).
Documentation : [index PFE](../../docs/src/pfe/README.md).

## Implémentations déplacées, recettes préservées

Les 55 implémentations sont réellement dans ces sous-dossiers ; les relais et
anciens chemins plats ont disparu. Les 55 sources v1 sont conservées exactement
dans `_archive/v1/*.py.txt` : pièces de provenance, pas des commandes exécutables.

Les recettes conservent leurs identités de sources archivées. Le résolveur vérifie
leurs empreintes puis exige que le code exécuté soit exactement leur relocation
mécanique : imports, chemins et accès explicites à cette provenance uniquement.
Il ne prétend pas que les octets du nouveau code ont l'ancienne empreinte.

Les imports utilisent `scripts.pfe.*`. Ne pas ajouter `__init__.py` ici : un
package local nommé `pfe` masquerait la bibliothèque utilisée.

`--resume` reste soumis aux contrôles d'origine : données, dépendances et archives
inchangées. Les recettes déjà divergentes avant migration restent refusées.
Une future modification métier exige une nouvelle version, pas une modification
de l'archive pour faire passer une ancienne recette.

[Contrat détaillé](../../docs/src/pfe/code-relocation.md)
