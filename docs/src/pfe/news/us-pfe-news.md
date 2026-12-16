# News primaires et extraction PFE hors modèle local

Premier lot du **16 octobre 2026**, sur la même année que les features hourly :
**14 octobre 2025 inclus → 14 octobre 2026 exclu**. L'assistant recherche et
annote les sources ; aucun serveur Ollama ni modèle local n'est nécessaire.
Les anciens jeux FNSPID/FinBERT et les graphes économiques restent inchangés.

## Inventaire et résultat

L'inventaire FNSPID utilisé pour le pilote porte sur **2020–2023**, avec fin
exclusive au 1er janvier 2024. Ses fichiers volumineux ne constituent donc pas
un corpus pour l'année hourly 2025–2026. Aucune nouvelle inférence FinBERT
n'est lancée pour masquer ce décalage.

| Élément | Résultat |
| --- | ---: |
| URLs primaires sélectionnées pour capture directe | 70 |
| Pages HTML reçues / tentatives indisponibles | 46 / 24 |
| Pages admises / rejetées après contrôle documentaire | 40 / 6 |
| Titres FDA supplémentaires inspectés sur le web | 4 |
| Documents admis au total | 44 |
| Articles avec heure publiée explicitement sourcée | 15 |
| Articles datés au jour seulement | 29 |
| Actions tradées avec au moins une association dans ce lot | 45 / 142 |
| Liaisons article–entité, facteurs macro compris | 90 |
| Faits PFE revus par l'assistant | 47 |
| Événements distincts, après rapprochement explicite | 43 |
| Parquets du lot final | 520 977 octets |

Les publications observées vont du **14/10/2025 au 07/10/2026**. Cette amplitude
ne prouve pas une couverture continue. Les huit publications Fed sont des
événements macro partagés, pas huit news propres à chaque action.

La sélection réutilise toutes les références HTML datées admissibles du graphe
économique v6, puis ajoute résultats d'entreprises, communiqués Fed et avis FDA.
Elle est **curatée, non exhaustive et non représentative du flux de news**.
Les communiqués d'émetteurs surreprésentent les partenariats et annonces favorables ;
quatre rappels de dispositifs médicaux ne suffisent pas à supprimer ce biais.

## Sources et publication

Les captures originales conservent URL, HTML brut, texte extrait, identifiant
PFE, empreintes, droits et horloge de réception. L'HTML peut contenir navigation
et pied de page : ce n'est pas une promesse de corps d'article nettoyé.
Le texte fourni à une future passe FinBERT est **le titre original seulement**,
jamais un résumé rédigé par l'assistant.

Exemples : [Apple, Q4 FY2025](https://www.apple.com/newsroom/2025/10/apple-reports-fourth-quarter-results/),
[Microsoft, FY26 Q1](https://www.microsoft.com/en-us/Investor/earnings/FY-2026-Q1/press-release-webcast),
[Boeing, acquisition de Spirit](https://investors.boeing.com/investors/news/press-release-details/2025/Boeing-Completes-Acquisition-of-Spirit-AeroSystems/default.aspx)
et [Fed, communiqué du 29/10/2025](https://www.federalreserve.gov/newsevents/pressreleases/monetary20251029a.htm).
Chaque ligne fournit sa propre URL.

Les quatre compléments FDA sont **des extraits de titre inspectés sur le web,
pas des articles HTML intégralement archivés**. La capture directe de l'index a
renvoyé une redirection, non suivie. Leur date correspond à la mise en ligne FDA
donnée dans l'[index officiel](https://www.fda.gov/medical-devices/medical-device-safety/medical-device-recalls-and-early-alerts),
pas au courrier antérieur du fabricant. Le hash de la transcription atteste le
fichier de revue local, **pas le contenu intégral du site FDA**.

| Champ | Règle |
| --- | --- |
| `published_date` | Jour corroboré ; période fiscale et date du rappel ne le remplacent pas. |
| `published_at` | Heure et fuseau explicites ; absence d'heure → valeur nulle. |
| `publication_precision` | `reported_timestamp` ou `day`, conservé à chaque étape. |
| `modified_values_json` | Modification séparée, jamais substituée à la publication. |
| `received_at`, `available_at` de l'article | Réception réelle, sans antidatage. |
| `available_at` du fait revu | Au plus tôt extraction puis revue réelles. |
| `coverage_status` | `unknown`, même quand plusieurs articles sont observés. |

Une heure CMS à minuit ou sans fuseau reste une date seule. Les communiqués
Fed indiquent explicitement heure et EDT/EST dans leur texte ; conversion UTC
à partir de cette preuve, pas du calendrier théorique des réunions.

Six pages sont écartées : quatre dates insuffisamment corroborées, une
contradiction entre métadonnée et ancienne date de référence TSMC, une page de
maintenance JNJ. Les rejets ne deviennent pas des absences de news. Le titre
générique du fichier ExxonMobil est remplacé par son titre exact présent dans
le corps ; `original_title` reste conservé.

## Extraction structurée

L'assistant fournit les réponses JSON ; `Extractor.import_response` applique
les schémas PFE et contrôles de preuve. Citation exacte, offsets, hash,
attribution, valeurs, unités et provenance sont validés. Les champs non
soutenus restent nuls, sans mécanisme économique ni direction future du cours
inventés.

| Tâche PFE | Faits | Portée |
| --- | ---: | --- |
| D — événements | 44 | Un événement documenté par article ; 43 identités distinctes. |
| A — relations | 2 | Oracle–AMD existante ; NVIDIA–Lilly en projet, donc arête inactive. |
| C — déclaration financière | 1 | Chiffre d'affaires Apple publié ; valeur, unité et libellé fiscal cités. |
| B — exposition | 0 | Pas de pourcentages ni pays déduits d'un titre. |

Les deux annonces Goldman Sachs et Chase relatives à Apple Card sont reliées
explicitement au même événement. Les deux preuves restent conservées ; le
transfert annoncé ne devient pas une opération déjà achevée. Les rappels FDA
ont le type PFE `other` et le sous-type local `product_recall` : aucune fausse
rupture d'approvisionnement n'est supposée.

La revue est celle du **même assistant**, pas une annotation humaine indépendante :
`independently_reviewed=False`. Validation de schéma et citation ne constituent
pas une évaluation indépendante de la justesse sémantique. Les **94 versions**
de faits comprennent 47 extractions et 47 revues, pas 94 observations distinctes.
Même distinction entre versions et identités dans les tables d'événements.

Alias explicites et datés à réception. Une marque commune n'est pas
automatiquement une société ; NASA n'est pas enregistrée comme entreprise ;
la Fed est routée vers `factor:us_monetary_policy`, hors des liens sociétés.

## Base créée et reprise

Lot final : `data/derived/pfe-news/20251014-20261014-reviewed-v2/`.

| Fichier | Contenu |
| --- | --- |
| `articles.parquet`, `source_documents.parquet` | Texte, publication, réception, provenance et emplacement du DocumentStore. |
| `article_entity_links.parquet`, `article_ticker_links.parquet` | Associations explicites ; GOOG/GOOGL partagent Alphabet. |
| `finbert_inputs.parquet` | Titres originaux et horloges ; aucun score synthétique. |
| `facts.parquet`, `facts.json`, `fact_annotations.parquet` | Versions, citations et identité de la revue assistant. |
| `events.parquet`, `event_entity_links.parquet`, `event_ids.json` | Historique PFE et rapprochement explicite entre documents. |
| `macro_event_routes.parquet` | Huit événements macro, seize versions extraction/revue, sans duplication par ticker. |
| `graph_nodes.parquet`, `graph_edges.parquet`, `statements.parquet` | Delta séparé, sans remplacement du graphe existant. |
| `ticker_coverage.parquet`, `monthly_ticker_coverage.parquet` | 142 titres et 1 846 cases ticker–mois, couverture inconnue. |
| `extraction_cache/`, `reviews/`, `manifest.json`, `report.json` | Réponses, revues persistées, empreintes et synthèse. |

Captures HTML : `data/external/pfe-news/20251014-20261014-curated-v1/`.
Extraits FDA : `data/external/pfe-news/web-excerpts-v1/`.
Les anciennes sorties de prévol sans manifest final ne sont pas la base admise.

Revalider/reprendre le lot existant, dans PowerShell :

```powershell
& .\.cache\pfe-hourly-venv\Scripts\python.exe scripts\pfe\news\build_us_pfe_news_extractions.py --check
& .\.cache\pfe-hourly-venv\Scripts\python.exe scripts\pfe\news\build_us_pfe_news_extractions.py --resume
```

Environnement PFE isolé Python ≥3.12, révision
`c300737e35f9fe7e4d2b5449e803f87270f1f8cf`. Les recettes refusent une entrée
ou un code modifié dans une destination scellée. Extension du corpus → nouvelle
configuration/destination, pas modification silencieuse des anciennes revues.

Collecte directe : **70 requêtes**, **8 347 646 octets** pour les réponses
réussies. Le budget conservateur persistant atteint **58 679 294 octets**,
réservations des échecs comprises : ce n'est pas le trafic réel. Inspection web
et tentative FDA hors de ce compteur. Aucun appel LSE. Construction/reprise
finale : **zéro GET**, aucune inférence GPU ni régénération des features
OHLCV/options.

## Limites avant benchmark

**Ce premier lot ne suffit pas à un benchmark annuel de sentiment.** Zéro
article signifie seulement aucun article sélectionné, pas « aucune news ».
Ne pas transformer ce trou en sentiment neutre ou en masque de flux complet.
Les contreparties internationales n'ont pas non plus une couverture exhaustive.

Réception et revue le 16/10/2026 : le contrôle PFE `events_asof` au 13/10/2026
retourne donc **zéro événement**, résultat attendu. Aucun sidecar historique
rétro-rempli n'est créé. Une vue à publication devra être séparée, explicitement
rétrospective et exclure ou qualifier les dates sans heure.

Suite prioritaire : corpus systématique couvrant les 142 titres et catégories
favorables/défavorables ; manifeste mensuel de couverture ; qualification des
heures/révisions ; revue indépendante ; vraie passe FinBERT sur les textes
originaux, puis benchmark hors sélection manuelle. Date de dépôt SEC et heure
d'acceptation ne remplacent pas la publication du communiqué.

Validation : **19 tests** PFE ; reprise des manifests et citations vérifiée ;
six scripts OHLCV/options/contexte gelés inchangés.

## Complément de recherche : inventaire, pas import

Le [tri du rapport news par ticker](news-research-triage.md) fournit une
liste dédoublonnée de sources candidates pour les 141 sociétés, sans promouvoir
les tableaux IA en faits. Sa revue FDA distingue désormais l'alerte Imager II
du **28/08/2026** de la mise à jour Class I du **25/09/2026** : cette dernière
est le jour retenu par l'index utilisé dans le premier lot. L'historique doit
être rectifié dans un nouveau lot, sans attribuer au mois d'août les éléments
ajoutés en septembre. Les anciens artefacts restent scellés et inchangés.

L'[intégration suivante est publiée](us-pfe-news-research-database.md) dans une
autre base : 135 articles et 153 faits revus au total, avec 7 060 candidats
toujours séparés. Elle ajoute la qualification FDA comme note versionnée,
pas comme une nouvelle date rétroactive pour tout le contenu existant.
