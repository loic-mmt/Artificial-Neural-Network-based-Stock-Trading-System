# Commandes news sentiment

FNSPID, FinBERT et RSS. Les [news PFE](../pfe/README.md) restent un autre chantier.

| Dossier | Commandes |
| --- | --- |
| `fnspid/` | `run_fnspid_news_benchmark.py` : inventaire, préparation et études |
| `pilot/` | Collecteurs Alpha Vantage/RSS et scoring FinBERT local |
| Racine | Export PIT, comparaison des modèles et lanceur Bash |

Depuis la racine du dépôt :

```powershell
.\.venv\Scripts\python.exe scripts\news_sentiment\fnspid\run_fnspid_news_benchmark.py --help
.\.venv\Scripts\python.exe scripts\news_sentiment\pilot\download_rss_news_sentiment_pilot.py --dry-run
```

Les implémentations sont ici ; les anciens chemins plats ont été supprimés.
Utiliser les chemins ci-dessus et les imports `scripts.news_sentiment.*`.

Les modules métier sous `src/trading_system/`, données, caches, configurations
et identités des études ne changent pas. Aucun nouvel essai ni appel réseau
implicite n'est ajouté. Le lanceur Bash retrouve la racine depuis son emplacement.

Ne pas ajouter `__init__.py` au dossier : un package local nommé
`news_sentiment` pourrait masquer la dépendance externe portant ce nom.

[Documentation](../../docs/src/news-sentiment/README.md) ·
[Inventaire des déplacements](layout.json)
