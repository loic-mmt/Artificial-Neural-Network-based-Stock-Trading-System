# Tests par domaine

- `data/` : collecte marché, contexte, nettoyage et vintages.
- `pfe/` : préparation PFE, preuves et lecteurs.
- `news_sentiment/` : collecte RSS, FinBERT et études FNSPID.
- `labels/` : labels, diagnostics et benchmark label/loss.
- `trading/` : backtests, décodage, états et shorts.
- `gnn/` : graphes et multimodal.
- `training/` : entraînement, comparaison et diagnostics.
- `features/` : features, différenciation fractionnaire et pondération.
- `models/` : modèles et contrats d'intégration.
- `visualization/` : catalogue, vues, graphiques et CLI.
- `core/` : architecture, artefacts, imports et inventaire des chemins.

Pytest découvre les sous-dossiers depuis `tests/`. Les imports utilisent la racine, `src/`,
`tests/` et `tests/features/` : ce dernier conserve le partage des fabriques de
données synthétiques du test de features avec les tests de sources optionnelles.
Les jeux réels et benchmarks ne sont pas déplacés ou relancés par cette organisation.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/core/test_repository_layout.py -q
```

Les tests nécessitant des dépendances optionnelles peuvent être ignorés quand
elles sont absentes. Les modules PFE requièrent leur environnement Python isolé.
