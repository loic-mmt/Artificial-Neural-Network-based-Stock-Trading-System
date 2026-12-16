# News PFE : collecte complémentaire et première revue

Extension du **17 octobre 2026**, après le [premier lot](us-pfe-news-research-database.md).
Il ne s'agit ni d'un nouveau benchmark ni d'une augmentation mécanique du
nombre de colonnes : davantage d'événements et de champs sourcés peuvent
alimenter les features d'activité, récence, type, statut, produits et graphe.

État plus récent : [revue des captures restantes](us-pfe-news-research-review.md),
**1 006 articles, 1 146 faits, 135/142 actions avec association vérifiée**.
Dernier lot : `v8_qualified`, snapshot `48a0b36f2ec0e5b6`. Les compteurs du
premier lot ci-dessous restent conservés comme historique.

## Résultat effectivement publié

| Élément | Avant | Après |
| --- | ---: | ---: |
| Articles admis | 135 | **203** |
| Faits revus | 153 | **211** |
| Actions avec association article–émetteur vérifiée | 78/142 | **96/142** |
| Preuves d'événements D | 137 | 191 |
| Relations A | 5 | 8 |
| Déclarations financières C | 11 | 12 |
| Événements distincts | 136 | 190 |
| Publications avec heure explicite / jour seul | 96 / 39 | 140 / 63 |

Les **58 ajouts** comprennent 54 événements, trois relations et une
déclaration financière. Parmi les événements : 42 confirmés et 12 plans
annoncés ; 14 portent des produits explicitement cités et trois une magnitude.
Les 7 060 propositions IA restent séparées, toutes `feature_eligible=False`.
Les revues sont celles de l'assistant, pas une validation humaine indépendante.

Nouvelles actions couvertes : **BMY, CMCSA, COST, EMR, EOG, F, FCX, FDX,
HAL, KO, LRCX, MMM, SPGI, STT, UPS, USB, VRTX, WM**.

Les trois relations sont Comcast Business–Cisco, SCAN Health Plan–Costco
et Intel–Cisco. Ce sont des collaborations explicitement sourcées, sans
pourcentage de dépendance inventé. Une disponibilité produit future ne rend
pas nécessairement future la collaboration qui le développe. Aucun lien
d'actionnariat déjà effectif n'est déduit d'une acquisition seulement annoncée.
Ces tables PFE restent distinctes du graphe économique principal.

La déclaration C conserve les revenus annuels HP de **55,3 milliards** et
la croissance publiée de **3,2 %**, pas les seuls revenus du quatrième
trimestre. Source : [publication originale HP](https://investor.hp.com/news-events/news/news-details/2025/HP-Inc--Reports-Fiscal-2025-Full-Year-and-Fourth-Quarter-Results/default.aspx).
Les magnitudes d'événements gardent leur échelle et leur preuve originale :
les livres sterling, dollars et millions d'acres ne sont pas comparables
numériquement et ne doivent pas être agrégés comme un même montant financier.

## Collecte des URLs restantes

| Inventaire | Nombre |
| --- | ---: |
| URLs non sélectionnées dans le premier lot | 5 181 |
| URLs HTML compatibles avec le collecteur borné | **4 851** |
| Liens nécessitant une qualification distincte | **330**, dont 36 identifiés PDF |

Le plan englobe les 4 851 URLs, pas seulement deux nouvelles URLs par titre.
Ordre déterministe : sociétés peu couvertes, tours équilibrés, priorité aux
événements autres que les seuls résultats. Aucune sélection par performances.
Les dates, sociétés et types proposés par l'IA servent à organiser la revue,
pas à qualifier les faits.

Collecte **terminée le 17 octobre à 01 h 13, Europe/Paris**, journaux dans
`.cache/pfe-news-extension/20261017-002656/` : **4 851 entrées traitées,
2 809 captures, 302 requêtes échouées/refusées, 1 740 entrées non tentées
après indisponibilité de leur hôte**. Les 3 111 GET ont conservé
579 490 612 octets de réponses réussies ; budget conservateur consommé :
1 212 830 516 octets, réservations des échecs comprises.
« Traité » n'est ni « téléchargé » ni « fait validé ».

Les refus précédents sont hérités. Pas de redirection, de retry ni de
contournement ; arrêt des nouvelles tentatives d'un hôte après deux échecs.
Bornes : 5 500 GET au plus, 2 Mio/réponse, 10 Gio réservés de façon
conservatrice, 12 secondes/requête et 0,5 seconde au minimum entre départs.
Ce budget est un plafond de cette collecte web, **pas un quota LSE** ; les
réservations des échecs ne mesurent pas le trafic reçu. Aucun appel LSE ni GPU.

## Checkpoint et admission

Checkpoint publié :
`data/derived/pfe-news/20251014-20261014-research-v2/checkpoints/ac5c71be7bfab3fe/`.
Il fige les 183 premières entrées du nouveau plan, dont 101 captures, avec
les états des sources du premier lot. La collecte principale s'est ensuite
terminée ailleurs, sans modifier ce checkpoint.

La qualification a produit 70 articles supplémentaires avant exclusion de
la page générique « Contact » et d'une publication NBCUniversal conflictuelle.
Il reste **68 nouveaux articles admis**. Dix-neuf en-têtes de publication
ont été inspectés explicitement ; sans fuseau/heure qualifié, le jour seul
est conservé. Une annonce est utilisable comme annonce : on ne demande pas
sa finalisation future pour l'enregistrer.

Contrôles et exclusions notables :

- NBCUniversal : métadonnées au 5 janvier, en-tête visible au 6 janvier 2026
  → article tenu hors base admise ; aucune sélection arbitraire du jour antérieur.
- Route IA `HUM` vers un titre UnitedHealthcare, route `NEM` vers un article
  météo : aucune attribution automatique à ces actions depuis le seul rapport.
- Le titre Kimberly-Clark cite un futur groupe de 32 milliards : ce nombre
  n'est pas injecté comme prix d'acquisition.
- Publication et prise d'effet sont distinctes : l'annonce Freeport précède
  la prise de fonction ; l'approbation réglementaire Verizon précède la clôture.
- Les citations sont exactes, avec normalisation des espaces seulement ;
  un titre SEO « and » n'est pas substitué au titre original « & ».
- Le court extrait Honeywell mélange résultat et guidance : aucun montant C
  n'est forcé en désactivant le refus PFE.

## Artefacts et reprise

| Emplacement | Rôle |
| --- | --- |
| `data/derived/pfe-news/20251014-20261014-research-v2/registry/` | Plan complet restant, exclusions, refus hérités et candidats inchangés. |
| `data/external/pfe-news/research-20251014-20261014-v2/` | Réponses, reçus, budget et progression vivante. |
| `research-v2/inherited/` | Copie scellée des entrées nécessaires du parent, avec identités d'événements conservées. |
| `research-v2/checkpoints/<empreinte>/` | Capture figée, documents PFE, préparation et revues résolues. |
| `research-v1/snapshots/e85b9a7ba01972df/` | Nouveau snapshot actif, conservant les preuves antérieures. |

Le lecteur existant suit le même `research-v1/database.json`. La valeur
`new_articles=159` du rapport technique est le cumul depuis les 44 articles
du tout premier corpus ; le delta de cette extension est **68**, pas 159.
Les compteurs du checkpoint ne décrivent pas la collecte vivante ultérieure.

Suivre ou reprendre uniquement après arrêt du collecteur actif :

```powershell
Get-Content data/external/pfe-news/research-20251014-20261014-v2/progress.json
.\.cache\pfe-hourly-venv\Scripts\python.exe -u scripts/pfe/news/extend_us_news_research.py --stage collect --resume
```

Un fichier `STOP` dans cette racine de collecte demande un arrêt coopératif.
Les budgets et reçus persistent ; aucune collecte terminée n'est réessayée
automatiquement. Les pages non compatibles nécessitent un import distinct.

Revalider/reprendre la publication de ce checkpoint sans nouveaux GET :

```powershell
.\.cache\pfe-hourly-venv\Scripts\python.exe -u scripts/pfe/news/publish_us_news_extension.py --checkpoint data/derived/pfe-news/20251014-20261014-research-v2/checkpoints/ac5c71be7bfab3fe --reviews configs/data/archive/us_news_research_extension_reviews_v2.json --resume
```

Chaque checkpoint est borné à 220 nouvelles captures pour les contrats PFE
figés de préparation/extraction. Pour les lots suivants : revue explicite,
fusion depuis le dernier snapshot approuvé et configuration versionnée.
Le garde-fou refuse de remplacer silencieusement une base active différente
du parent attendu. Une capture supplémentaire ne devient jamais un fait
approuvé parce que le collecteur termine.

## Validation et limites

**60 tests passent**. Audit réel : 422 versions extraction/revue et leurs
documents contrôlés ; 306 anciennes versions préservées à l'identique ;
137 associations fact–event antérieures conservées ; six scripts de
collecte/features gelés inchangés. Reprise de publication sans extraction
supplémentaire, mêmes artefacts et même pointeur.

Les vues antérieures au 13 octobre 2026 restent vides : réception et revue
ne sont pas antidatées. Pas de nouveaux scores FinBERT, embeddings ou
sidecars hourly ; pas de prétention à une couverture news annuelle complète.
Les données sont désormais plus riches pour ces futurs calculs, mais le
modèle et les benchmarks existants ne changent pas dans cette étape.
