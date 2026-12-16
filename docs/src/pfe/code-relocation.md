# Relocation du code PFE — v2

Les commandes sont réellement sous `scripts/pfe/{ohlcv,options,context,graph,news}/`.
La racine `scripts/` ne garde plus les anciens CLI. Les arguments et les destinations
de données restent identiques ; seuls les chemins de commande/import changent.

```powershell
.\.cache\pfe-hourly-venv\Scripts\python.exe scripts\pfe\run_us_pfe_completion.py --help
.\.cache\pfe-hourly-venv\Scripts\python.exe scripts\pfe\options\resume_us_options_pfe.py --help
```

## Deux identités distinctes

| Objet | Identité et contrôle |
| --- | --- |
| Source scellée v1 | Texte exact dans `scripts/pfe/_archive/v1/*.py.txt`, empreinte conservée dans le manifeste |
| Implémentation exécutée v2 | Fichier réel du sous-dossier, octets obligatoirement égaux à la transformation mécanique de la source v1 |
| Ancienne recette | Chemins logiques et empreintes v1 conservés ; aucune réécriture des recettes ou reçus |
| Données, code métier, bibliothèque native | Empreintes physiques inchangées ; aucune substitution par l'archive |

Le [manifeste](../../../scripts/pfe/layout.json) relie ancien chemin logique,
source archivée et implémentation actuelle. Le
[transformateur](../../../scripts/pfe/_source_layout.py) est déterministe :
bootstrap indépendant de la profondeur, imports qualifiés, destinations des
sous-processus, lien documentaire et accès explicites à la provenance archivée.
Il ne change aucune formule, requête réseau, règle de disponibilité ou format de données.

Le [résolveur](../../../scripts/pfe/_source_identity.py) vérifie l'empreinte de
l'archive **et** les octets de la relocation. `sealed_sha256` désigne explicitement
l'identité de la source archivée, jamais l'empreinte physique du nouveau fichier.
`sealed_code` conserve les identifiants logiques présents dans les recettes.
Les anciennes chaînes `scripts/xxx.py` subsistant dans ces métadonnées sont des
identifiants de provenance, pas des commandes encore disponibles.

## Reprise et limites

- Aucun artefact, jeu de données, recette ou reçu n'est réécrit par la migration.
- Une recette auparavant valide garde ses contrôles de sources, entrées et environnement.
- Une archive altérée ou une modification métier du code relocalisé est refusée.
- Un ancien brouillon déjà divergent reste divergent ; aucune empreinte n'est corrigée pour le faire passer.
- La relocation ne rend pas portables des chemins absolus entre machines et ne complète aucune donnée manquante.
- Pour changer une formule ou le comportement d'un script : nouvelle version de code/recette et destination appropriée, pas modification de l'archive.

Les tests vérifient les 55 paires archive/runtime, la conservation des identités,
le refus de mutations et l'absence de substitution des empreintes de données.
Les archives `.txt` ne sont ni importées ni exécutées. Les fins de ligne LF sont
fixées dans `.gitattributes` pour préserver ces contrôles après checkout Windows.

## Relocation des configurations de données

Les 41 anciens fichiers plats de `configs/data/` sont regroupés en
[10 configurations courantes et 28 archives](../../../configs/data/README.md),
avec [3 fichiers de dépendances séparés](../../../requirements/pfe/README.md).
Le [manifeste dédié](../../../configs/data/layout.json) conserve les noms d'origine,
destinations, rôles et SHA-256 avant déplacement. Aucun contenu n'est réécrit.
Les défauts des scripts ne sont pas remplacés automatiquement par la plus grande
version : les lots news et deltas GNN ne sont pas interchangeables.
Le profil courant est explicite dans `current_profile` ; un défaut de script
historique ne rend plus sa configuration active. Les défauts de ces outils de
reconstruction restent inchangés et peuvent donc désigner une archive.

Le [résolveur de configurations](../../../src/trading_system/config_paths.py)
associe les anciens identifiants de recette à leur fichier physique déplacé.
`sealed_inputs` garde les clés logiques, mais calcule les empreintes des **octets
réels** de l'entrée ; une modification de configuration reste donc détectée.
`logical_path` conserve la clé utilisée par les audits et `sealed_code` garde
l'identité des fingerprints de publication contenant aussi des configurations.
Les recettes, reçus, snapshots et leurs identités ne sont pas réécrits.
Le manifeste v2 mémorise aussi les emplacements physiques intermédiaires dans
`previous_paths`, y compris avant séparation des dépendances Python. Ces chaînes
sont résolues pour les métadonnées, sans recréer de copies aux anciens chemins.

La transformation mécanique des scripts inclut uniquement ces chemins et accès
de provenance. La validation du manifeste est mémorisée par son contenu ; les
empreintes de fichiers sont toujours calculées sur les vrais octets. Cette
réorganisation ne télécharge ni ne recalcule aucune feature.
