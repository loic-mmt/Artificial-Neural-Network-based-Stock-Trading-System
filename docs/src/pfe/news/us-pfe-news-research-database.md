# Intégration du rapport news dans la base PFE

Lot du **16 octobre 2026**, après le [tri du rapport IA](news-research-triage.md).
Les 7 060 candidats sont enregistrés, mais ne deviennent pas automatiquement
des faits. Les [44 documents du premier lot](us-pfe-news.md) restent scellés ;
une nouvelle base fusionne leurs données avec les sources qualifiées du rapport.

## État actuel — extension du 17 octobre 2026

La [collecte complémentaire et sa première revue](us-pfe-news-research-extension.md),
puis la [revue des captures restantes](us-pfe-news-research-review.md),
portent la base active à **1 006 articles, 1 146 faits revus et 135/142 actions
avec association article–émetteur vérifiée**. Les anciennes preuves sont
conservées ; la collecte est terminée, pas la revue de toutes les captures.
Le pointeur actif désigne `snapshots/48a0b36f2ec0e5b6` (lot `v8_qualified`).
Dernier ajout : 267 articles et 295 faits ; aucun score FinBERT ni sidecar
historique créé. Les 7 060 candidats IA restent hors features.

## Premier lot publié — 16 octobre 2026

| Élément | Résultat |
| --- | ---: |
| Candidats enregistrés, toujours hors features | 7 060 |
| URLs inventoriées | 5 469 |
| Documents sélectionnés dans ce premier lot de collecte | 288, sur 141 sociétés |
| GET réellement tentés | 250 |
| Captures HTML conservées / documents réutilisés | 179 / 3 |
| Requêtes refusées ou échouées / non tentées après échecs de l'hôte | 71 / 35 |
| Captures avec publication qualifiée / à revoir | 92 / 87 |
| Page générique tenue hors base admise | 1, titre « Contact » |
| Articles admis, ancien lot compris | **135**, dont **91 nouveaux** |
| Faits PFE revus, ancien lot compris | **153**, dont **106 nouveaux** |
| Répartition des faits | 137 D, cinq A, onze C |
| Événements distincts | 136 ; 137 preuves D, dont deux pour Apple Card |
| Titres avec au moins une association article–émetteur revue | **78 / 142** |
| Publications avec heure explicite conservée / au jour seulement | 96 / 39 |

Les autres URLs restent dans l'inventaire, pas marquées comme dépourvues de
news. La collecte est bornée : deux documents datés par société, priorités
primaires explicites, aucun classement selon performances. Les 5 181 URLs
non sélectionnées dans ce lot n'ont pas toutes été tentées.

Corps archivés : **81 651 620 octets**. Budget conservateur consommé :
**230 549 412 octets**, réservations des échecs comprises ; ce dernier nombre
n'est pas le trafic réel. Limites : 320 requêtes, 2 Mio par réponse,
768 Mio réservés, 15 secondes par requête. Pas de redirection, de retry, de
proxy ou de contournement des refus ; arrêt des nouvelles tentatives vers un
hôte après deux échecs. Aucun appel LSE et aucune inférence GPU.

## Admission et corrections

Les tableaux IA ne sont jamais convertis mécaniquement en faits PFE.
Une configuration de revue explicite sélectionne les extraits du document
original et les champs soutenus. PFE valide schéma, citations, offsets, nombres,
unités, identité du document et horloges. Seuls les espaces peuvent être
normalisés pour retrouver une citation ; le texte exact est ensuite conservé.

Les 106 ajouts comprennent 91 événements minimaux documentés par leur titre,
deux engagements distincts NVIDIA/Microsoft envers Anthropic, trois relations
commerciales et dix déclarations financières. Les revues sont celles de
l'assistant, **pas une validation humaine indépendante**. Une présence numérique
dans le texte ne suffit pas à valider son attribution ; cette attribution est
revue séparément dans la configuration.

Les finances séparent actual/guidance et GAAP/ajusté lorsque la preuve le permet.
Les bornes EPS Air Products restent **12,85–13,15**, sans midpoint inventé.
Les périodes non soutenues par le court extrait restent nulles : onze faits C
ne signifient pas que les 162 colonnes financières PFE sont désormais remplies.
Les trois relations nouvelles incluent deux existantes et une prévue ; la
relation prévue n'est pas une arête économique active. Une acquisition annoncée
n'est pas transformée en relation d'actionnariat déjà effective.

Une **annonce est bien une information utilisable à sa publication** : il
n'est pas nécessaire d'attendre de connaître la finalisation future pour
enregistrer l'événement. Le statut annoncé/prévu reste celui connu à cette
date ; une finalisation ou une annulation ultérieure constitue une nouvelle
information, sans réécriture du passé. La revue porte sur ce qui était
effectivement annoncé, son auteur, ses champs et sa publication, pas sur la
réalisation future de l'annonce. Cela ne lève pas la réserve distincte sur
la disponibilité historique des documents capturés aujourd'hui.

Des conflits horaires réels apparaissent : Microsoft/Anthropic donne plusieurs
horloges dans ses métadonnées ; Micron Q1 FY2026 présente un écart entre
l'heure visible et le JSON-LD. Dans ces cas, **jour seul**, pas choix arbitraire
de la précision la plus élevée.

Pour BSX/Imager II, une qualification séparée distingue l'alerte du **28/08**
de la mise à jour Class I du **25/09**. Le jour du document existant reste
conservé comme jour de mise à jour ; aucune information ajoutée en septembre
n'est rétroattribuée à août. Le premier lot n'est pas réécrit.

Les pages HTML capturées aujourd'hui peuvent contenir navigation, liens et
contenus annexes plus récents que l'article. Une date de publication ancienne
ne certifie donc pas l'ancienneté de tout le corps actuel. Aucun embedding
de ces pages complètes ni score FinBERT n'est produit. Les entrées FinBERT
proposées sont les titres originaux, non les mécanismes rédigés par l'IA.

## Base et séparation des tables

Racine : `data/derived/pfe-news/20251014-20261014-research-v1/`.
`database.json` désigne le snapshot actif et l'empreinte de son manifest.

| Emplacement | Usage |
| --- | --- |
| `registry/` | Les 7 060 candidats, occurrences, sources, routes proposées et plan de collecte. |
| `prepared/` | Documents avec publication qualifiée et inventaire des refus/revues restantes. |
| `snapshots/<empreinte>/articles.parquet` | 135 articles originaux admis, sans la page générique. |
| `facts.parquet`, `facts.json`, `fact_annotations.parquet` | Versions extraction/revue et portée de la validation. |
| `events.parquet`, `event_entity_links.parquet` | Preuves d'événements et associations ; compter `event_id` distinct, pas les versions. |
| `graph_nodes.parquet`, `graph_edges.parquet`, `statements.parquet` | Relations et déclarations financières PFE, séparées du graphe économique principal. |
| `candidate_review.parquet`, `candidate_sources.parquet` | État de revue des propositions IA ; aucun candidat directement éligible aux features. |
| `source_inventory.parquet`, `document_inventory.parquet` | État explicite de chaque source et des captures du lot. |
| `source_qualification_notes.parquet` | Qualification temporelle FDA, sans modification des anciennes preuves. |
| `ticker_coverage.parquet`, `monthly_ticker_coverage.parquet` | Couverture observée, toujours `unknown`, jamais preuve de zéro news. |

Captures et reçus :
`data/external/pfe-news/research-20251014-20261014-v1/`.
Les verrous et fichiers temporaires ne sont pas des preuves figées dans le
manifest du snapshot. Les anciens snapshots ne sont pas écrasés.

État des propositions IA : **6 598** attendent leur source/revue ; **216** ont
au moins une source capturée à qualifier ; **246** ont une source qualifiée
mais leurs champs restent à revoir. Même ces 246 ne deviennent pas
automatiquement valides parce qu'un événement minimal a été extrait du même
document. `feature_eligible=False` sur les 7 060 lignes de candidats.

## Lire la base

Le lecteur **v2**, corrigé pour les horloges de revue identiques, fonctionne
dans l'environnement applicatif Python 3.10 ; la
production des extractions utilise l'environnement PFE isolé Python ≥3.12.

```python
from trading_system.data import load_news_database

database = load_news_database(
    "data/derived/pfe-news/20251014-20261014-research-v1"
)
articles = database["articles"]
facts = database["facts"]  # dernières versions approuvées seulement
```

Les candidats sont absents par défaut. `include_candidates=True` les expose
séparément pour la revue, sans les mélanger aux faits. Chaque table lue est
vérifiée par hash ; `verify_evidence=True` ajoute l'audit intégral des archives
d'extraction. Le chemin du pointeur et les chemins du manifest sont contrôlés.

Ce point d'entrée utilise `pfe_news_reader.py` (version 2). L'ancien lecteur
de `pfe_news_database.py` reste uniquement pour compatibilité des recettes
scellées : ne plus l'importer pour consommer la base. Le lecteur v2 suit
l'historique réel des faits pour départager les versions, sans masquer un
rejet ultérieur ni abaisser la disponibilité des alias. Il restitue les
**59 preuves relationnelles actives**, dont les douze omises par v1 ;
archives, pointeur et autres tables sont inchangés. Voir le
[correctif et sa validation](us-pfe-news-research-review.md#correctif-du-lecteur--v2).

`decision_at="2026-10-13T23:59:59Z"` retourne des vues vides : réception,
extraction et revue ont lieu plus tard. **Aucune disponibilité n'est antidatée.**
Un futur backtest à publication devra utiliser une vue reconstruite distincte,
avec ses limites documentaires ; ce lot ne devient pas historiquement certifié.

## Reprise et reste à faire

```powershell
& .\.cache\pfe-hourly-venv\Scripts\python.exe scripts\pfe\news\run_us_news_research_ingestion.py --resume
```

Reprend les étapes enregistrer → collecter → préparer → publier, avec les
mêmes recettes et budgets. Après achèvement : aucun nouveau GET ni aucune
nouvelle inférence/extraction. L'option `--stage publish` ne rejoue que la
publication. Étendre l'univers collecté ou changer la revue → nouvelles
configurations/destinations versionnées, pas retries automatiques des refus.

Le lecteur n'active pas ces données dans les modèles existants. Aucun sidecar
hourly ni benchmark n'est lancé ici. Restent la collecte complémentaire,
la qualification des 87 captures en attente, la revue des autres champs,
la couverture annuelle et l'évaluation indépendante. Ce sont des données de
recherche partiellement qualifiées, pas un flux exhaustif de marché.

Validation finale : **51 tests passent** dans l'environnement PFE ; reprise
complète sans nouveau GET ; 306 versions extraction/revue contrôlées contre
leurs sources ; vues historiques vides avant réception ; six scripts gelés
inchangés et rapport utilisateur brut conservé à l'identique.
