# Configurations de données

**10 configurations courantes**, **28 historiques**, **3 fichiers de dépendances séparés**.
Les 41 fichiers d'origine gardent exactement leurs octets.
Aucun doublon exact ; aucune configuration supprimée.

| Dossier | Usage |
| --- | --- |
| `active/` | Uniquement les 10 configurations du profil courant retenu |
| `archive/` | 28 fichiers de reconstruction/rejeu, même si un ancien outil les lit encore par défaut |
| [requirements/pfe/](../../requirements/pfe/README.md) | 3 fichiers de dépendances Python, hors configurations de données |

Inventaire exhaustif, rôles, consommateurs et empreintes : [layout.json](layout.json).
Le champ `current_profile` définit explicitement les rôles courants. Une référence
dans un vieux script ne suffit plus à classer un fichier actif. Le numéro maximal
ne remplace pas automatiquement les autres schémas ou lots.

## Profil courant retenu

| Besoin | Configuration |
| --- | --- |
| Graphe : identités et cotations | [securities](active/us_counterparty_securities_v1.json) |
| Graphe : relations entre contreparties | [relations](active/us_counterparty_relations_v1.json) |
| Graphe : complément de contreparties | [supplement](active/us_counterparty_supplement_v1.json) |
| Graphe : faits économiques de base | [facts](active/us_economic_facts_v1.json) |
| Graphe : secteurs et relations économiques | [economic relations](active/us_economic_relations_v1.json) |
| Graphe : dernier delta documenté pour la production v6 | [GNN v4](active/us_economic_gnn_v4.json), sélection explicite avec `--curation` |
| Préparation : complétion | [completion v2](active/us_pfe_completion_v2.json) |
| Préparation : données minute/intrabar | [minute v1](active/us_minute_pfe_v1.json) |
| News : dernier lot qualifié documenté | [lot v8 qualifié](active/us_news_research_review_v8_qualified.json), sélection explicite avec `--config` |
| News : décisions vérifiées du lot | [revues v8 qualifiées](active/us_news_research_reviews_v8_qualified.json) |

Il reste donc **6 configurations de graphe, 2 de préparation et 2 de news** :
des fonctions différentes, pas dix versions concurrentes d'un même réglage.
Ce profil est un index de choix, pas un nouvel ordonnanceur. Ces fichiers ne
sont pas tous chargés à chaque entraînement ; les données déjà produites peuvent
être consommées sans rejouer leur préparation.

Les fichiers `review_*` au singulier décrivent le pipeline/lot ; `reviews_*` au
pluriel contiennent les décisions et faits vérifiés. Ce ne sont pas des doublons.
Les lots successifs n'ont pas tous le même parent et les deltas GNN ne sont pas
des bases complètes interchangeables. Les valeurs et défauts ne sont pas changés
par cette réorganisation.

Les scripts historiques conservent leurs défauts pour le rejeu : par exemple,
le delta GNN v3 et le lot news v3 sont désormais dans `archive/`. Les anciens lots
d'ingestion, extensions, sources et extractions news y sont également rangés.
Les archiver ne signifie ni les effacer ni remplacer leurs valeurs par celles du
lot v8. Le dernier lot news s'appuie sur des snapshots/inventaires déjà construits.

Les commandes et imports du projet utilisent les nouveaux chemins. Exemple :

```powershell
$config = "configs/data/active/us_news_research_review_v8_qualified.json"
$reviews = "configs/data/active/us_news_research_reviews_v8_qualified.json"
```

## Recettes et historique

Les anciens chemins présents dans des recettes sont des identifiants logiques.
Le résolveur les rattache au fichier déplacé et vérifie ses **octets réels** :
aucun checksum d'une ancienne configuration n'est substitué à une nouvelle valeur.
Les clés et identités des recettes/reçus restent inchangées, sans réécriture des
données ou snapshots existants. Un changement de contenu reste refusé à la reprise.
Les anciens chemins plats ne sont pas des alias de fichiers à utiliser en CLI.
Les anciens emplacements physiques `configs/data/active/...` des fichiers
reclassés restent reconnus comme identifiants de métadonnées via `previous_paths`.
Ils ne créent pas de copies ou de liens de fichiers à l'ancien emplacement.
L'exception `.gitignore` est limitée à `configs/data/archive/*.json` : les
historiques de configuration restent versionnables, sans inclure les archives de données.

La transformation mécanique des scripts PFE tient compte de cette relocation ;
les sources scellées restent inchangées : [contrat de provenance](../../docs/src/pfe/code-relocation.md).

Une nouvelle version doit être ajoutée explicitement au manifeste, avec son rôle.
Ne pas supprimer une archive parce qu'un numéro supérieur existe : vérifier ses
consommateurs, recettes, snapshots et contrôles de régression d'abord.
