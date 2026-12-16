# Dépendances de l'environnement PFE

Trois fichiers déplacés depuis `configs/data/active/`, sans modifier les versions :

| Fichier | Usage |
| --- | --- |
| [us_hourly_pfe_requirements.txt](us_hourly_pfe_requirements.txt) | Environnement PFE isolé, distinct de l'environnement d'entraînement |
| [us_hourly_pfe_native_requirements.txt](us_hourly_pfe_native_requirements.txt) | Outils de compilation native optionnels |
| [us_pfe_context_requirements.txt](us_pfe_context_requirements.txt) | Dépendances complémentaires des features de contexte |

Exemple, depuis la racine :

```powershell
.\.cache\pfe-hourly-venv\Scripts\python.exe -m pip install -r requirements/pfe/us_hourly_pfe_requirements.txt
```

La réorganisation ne lance aucune installation. Ces fichiers ne comptent plus
parmi les configurations de données actives. Leurs empreintes et anciens
identifiants restent dans le [manifeste de relocation](../../configs/data/layout.json).

[Configurations de données](../../configs/data/README.md)
