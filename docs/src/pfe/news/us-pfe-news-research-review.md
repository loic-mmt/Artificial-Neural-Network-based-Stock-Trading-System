# News PFE : revue des captures restantes

Lot du **17 octobre 2026**, après la [première extension](us-pfe-news-research-extension.md).
Objectif : exploiter les documents déjà téléchargés, sans confondre une URL
accessible, une publication datée et un fait effectivement étayé.

## Correctif du lecteur — v2

**Défaut corrigé le 17 octobre 2026 : 59/59 preuves relationnelles
approuvées et actives sont restituées, contre 47 avec le lecteur v1.**
Les douze preuves masquées, dont quatre du dernier lot, redeviennent
accessibles sans réécrire les tables ou abaisser leurs horloges.

Le lecteur corrigé est séparé des fonctions de publication figées :
`src/trading_system/data/pfe_news_reader.py`, version 2. Import recommandé :

```python
from trading_system.data import load_news_database
```

L'import direct depuis `trading_system.data.pfe_news_reader` est équivalent.
L'ancien `trading_system.data.pfe_news_database` reste conservé pour les
empreintes et reprises des publications ; ne plus utiliser son lecteur v1
pour consommer la base. Aucune autre fonction des scripts publiés ne change.

Le correctif utilise l'historique réellement disponible dans `facts.parquet`
pour identifier la dernière extraction/revue, puis retrouve ses projections
graphe, événements et finances. Il conserve aussi la disponibilité dérivée
des alias : un alias connu plus tard ne rend pas un fait utilisable plus tôt.
Un rejet récent retire la preuve ; une réapprobation plus récente peut la
rétablir. Origine, contenu et périodes des projections doivent correspondre
à la version source. Une projection ne peut pas hériter d'une ancienne
approbation après rejet.

Pour un export partiel sans historique de faits, le départage à heure égale
est déterministe et conservateur : revue explicite avant extraction, rejet
avant approbation, état inactif avant actif. Cela ne donne aucune priorité
à une approbation ancienne contre un rejet ou une extraction plus récents.

**129 tests news passent, sans `xfail` ; les 41 tests du lecteur passent
aussi sous Python 3.10.7 dans `.venv`.** Tests : ordre des lignes inversé,
rejet puis réapprobation, coupures temporelles, alias tardifs, périodes,
provenance, plusieurs arêtes par fait et absence d'écriture. L'ancien test
marqué `xfail` est devenu un test ordinaire.

Les approbations simultanées incompatibles, sans historique suffisant pour
les départager, sont refusées explicitement ; les doublons identiques sont
fusionnés sans changer la preuve.

Audit sur `snapshots/48a0b36f2ec0e5b6` : douze preuves récupérées, aucune
autre ligne modifiée ; 1 006 articles, 1 146 faits approuvés, 994 preuves
d'événements et 35 déclarations financières inchangés. Les relations prévues
restent exclues, les 7 060 candidats IA restent hors features et les vues
au 13 octobre 2026 restent vides. Pointeur, manifest et tous les fichiers
du snapshot gardent leurs empreintes. La reprise v8 retourne le même
snapshot sans nouvelle extraction. Les scripts gelés et le module de
publication v1 conservent leurs empreintes ; aucun recalcul de sidecars.

Compte rendu séparé :
`data/derived/pfe-news/20251014-20261014-research-v8-qualified/reader-v2-validation.json`.
L'audit `validation-v8.json` et le constat ci-dessous sont conservés comme
historique du défaut v1 ; ils ne décrivent plus l'état du lecteur courant.

## Poursuite publiée — lot v8 qualifié

| Élément | Avant | Après |
| --- | ---: | ---: |
| Articles admis | 739 | **1 006** |
| Faits revus | 851 | **1 146** |
| Actions avec association article–émetteur vérifiée | 135/142 | **135/142** |
| Preuves d'événements D | 727 | 994 |
| Relations économiques A | 93 | 117 |
| Déclarations financières C | 31 | 35 |
| Événements distincts | 726 | 993 |
| Publications avec heure explicite / jour seul | 587 / 152 | 797 / 209 |

**267 articles et 295 faits ajoutés : 267 événements, 24 preuves
relationnelles et quatre déclarations financières.** Vingt-sept autres
sources sont explicitement exclues ou tenues en attente. Les événements
comprennent 73 annonces de produits, 19 changements de direction, sept
résultats financiers, six acquisitions annoncées ou finalisées, quatre
contentieux, une décision réglementaire et 157 autres annonces. Parmi ces
dernières : contrats, projets industriels, études cliniques, engagements,
dividendes et financements ; aucune valeur prédictive n'en est déduite.
**69 événements sont confirmés et 198 restent des plans annoncés.**
Vingt-cinq événements portent des produits explicitement cités.

### Contrats, partenaires et sens des relations

Les 24 faits A se répartissent entre **19 preuves de relations existantes
et cinq prévues**. Ce ne sont pas 24 nouvelles paires indépendantes : deux
contrats SLB–Kuwait Oil Company apportent deux preuves distinctes.

- SLB : collaboration NVIDIA, fourniture à Azule Energy, Kuwait Oil Company,
  Mubadala Energy et ADNOC. Les contrats attribués sont des événements
  confirmés, sans prétendre que les prestations futures sont déjà réalisées
  ou les montants encaissés.
- Emerson : fourniture déjà déployée à Aramco et contrat BP ; prestations
  prévues pour Oncor, Equinor et Strategic Biofuels. Un accord-cadre incluant
  des options n'est pas un volume garanti de commandes.
- Caterpillar : collaborations FieldAI et Luck Stone, sans pourcentage de
  dépendance ou effet causal sur les performances inventé.
- IBM : NASA, Lockheed Martin et SAP. Pour le hub suisse, la collaboration
  existe, mais cela ne prouve pas que le futur ordinateur quantique est
  déjà installé ou opérationnel.
- Apple : conception d'accessoires avec LG Electronics et Schneider Electric.
  Cette gamme est distincte des annonces HomePod, Apple TV et HomeView,
  même si elles partagent leur date de publication.
- **AT&T est client de Corning**, **Microsoft client d'AMD**, et **CVS Health
  utilisateur prévu de Salesforce**, pas l'inverse. La collaboration
  préexistante CVS/Salesforce ne suffit pas à déclarer ce nouveau déploiement
  Agentforce déjà opérationnel.
- Qualcomm : collaboration Hugging Face existante ; sélection comme
  fournisseur de BMW Group prospective. L'archive Qualcomm ne contient que
  son titre : aucune valeur, exclusivité ou livraison n'est supposée.
- TI/NVIDIA : collaboration robotique explicitement en cours, distincte de
  la disponibilité future de certaines architectures ou démonstrations.

Les **cinq faits prévus restent hors graphe actif**. Les 19 preuves de
relations existantes sont conservées et approuvées dans les tables brutes ;
le lecteur courant n'en retourne que 15, à cause du défaut décrit ci-dessous.
Sources
illustratives : [contrat Mutriba SLB](https://www.slb.com/newsroom/press-release/2026/pr-2026-0203-slb-koc-mutriba),
[déploiement Emerson/Aramco](https://www.emerson.com/en/corporate/news/2026/emerson-aramco-deploy-ai-solution-higher-refinery-yield-volume),
[déploiement annoncé CVS/Salesforce](https://www.prnewswire.com/news-releases/cvs-health-to-deliver-faster-more-personalized-call-center-care-for-millions-of-members-with-salesforces-agentforce-health-302783519.html).

### Pièges écartés lors de la revue

- **Sensia** : projet de dissolution annoncé en novembre 2025, puis
  [clôture distincte en avril 2026](https://www.slb.com/newsroom/updates/2026/2026-0401-sensia-update).
  Le communiqué initial précise que SLB et Rockwell continueront de
  collaborer. Aucun lien général SLB–Rockwell n'est donc déclaré terminé
  du seul fait de la dissolution de leur coentreprise.
- **Merck/Eisai** : le titre LEAP concerné cite WELIREG et LENVIMA, pas
  KEYTRUDA. Ce dernier produit a été retiré lors du contrôle préalable.
  Les mises à jour d'essais Merck et Amgen restent `other`, pas des
  autorisations réglementaires. Une injonction préliminaire n'est pas un
  jugement définitif.
- **Merck/Cidara** : réalisation de l'offre publique et finalisation de la
  fusion ne sont pas assimilées. La fusion encore annoncée reste un plan.
- **Dirigeants** : nominations Cisco et IBM effectives le jour même sont
  confirmées ; changements TI, UnitedHealth, Honeywell, Merck et S&P Global
  à date future restent annoncés. Le titre seul ne tranche pas cette date.
- **Apple/Siri AI** : la limitation de disponibilité européenne est conservée
  comme déclaration d'Apple. Son attribution au DMA n'est pas transformée
  en conclusion juridique indépendante.
- **Doublons et acteurs** : copie du spin-off Honeywell déjà admise, version
  française de la retraite Apple et copie Merck/Gilead non réimportées.
  Marques KFC, Kotex, Kleenex, Thinx, Reese's et filiales ne sont pas
  automatiquement remplacées par un ticker parent. Le MoU SLB/PDVSA reste
  en attente : aucune autorisation ou activité réalisée n'est inférée.

Les quatre faits C conservent les ventes Home Depot de **41,8 et
47,9 milliards de dollars**, les revenus Apple de **111,2 milliards** et le
BPA dilué attribuable Kimberly-Clark de **2,00 dollars**. Ce dernier n'est
ni le BPA ajusté de 1,97 ni le BPA des activités poursuivies de 1,70.
Les ventes comparables ne remplacent pas les ventes totales ; les ventes
du réseau franchisé McDonald's ne deviennent pas du chiffre d'affaires
corporate. Aucune clôture fiscale n'est inventée lorsque la courte preuve
ne la donne pas. Pour Apple, seul le libellé `March quarter` est conservé,
sans ajouter une année fiscale absente de l'extrait.

### Artefacts et vérifications du lot v8

Configuration : `configs/data/active/us_news_research_review_v8_qualified.json`.
Revues : `configs/data/active/us_news_research_reviews_v8_qualified.json`.
Checkpoint : `data/derived/pfe-news/20251014-20261014-research-v8-qualified/checkpoints/4bcd83050aacf666/`.
Snapshot actif : **`snapshots/48a0b36f2ec0e5b6`**, base `research-v1`.
Empreinte du manifest :
`f2770f5a67f57a6c2341041b87e3836c136ca01eb72144073745ed22a0bd1c6b`.
Audit séparé, avec les douze omissions et leurs identifiants de preuve :
`data/derived/pfe-news/20251014-20261014-research-v8-qualified/validation-v8.json`.

**92 tests passent ; un test de non-régression supplémentaire est marqué
`xfail` strict pour le défaut connu du lecteur.** L'audit revalide les 1 006 SourceDocuments et
2 292 versions d'extraction/revue ; les 739 articles parents, 1 702 versions
de faits, horloges des articles/faits/associations et identifiants d'événement sont conservés.
Les vues historiques au 13 octobre 2026 restent vides et les six scripts
figés de collecte/features gardent leurs empreintes.

### Constat initial — défaut du lecteur v1, corrigé en v2

Avant le correctif v2, les données de source étaient validées, mais la vue du lecteur v1
masque **12 preuves relationnelles approuvées**, dont **quatre nouvelles** :
SLB–Mubadala Energy, le contrat SLB–Kuwait Oil Company du 30 juin,
Caterpillar–FieldAI et Caterpillar–Luck Stone. Dans l'environnement audité,
**59 preuves brutes approuvées/actives donnent seulement 47 lignes dans
la vue du lecteur**. Huit omissions touchent donc des preuves des lots
précédents, dont les données brutes sont néanmoins inchangées.

Cause : l'ajout d'un nouvel alias peut ramener l'heure de disponibilité de
l'extraction et celle de sa revue à la même heure de connaissance de l'alias.
Le lecteur trie uniquement `available_at`, puis conserve la dernière ligne
par fait/arête. Le tri non stable peut retenir la version `unreviewed`,
inactive, au lieu de sa revue `approved`. Le filtre suivant masque alors
la preuve. Le nombre exact d'omissions peut varier avec l'ordre des lignes
ou l'environnement ; ce n'est pas une invalidation des sources.

Le test `tests/pfe/news/test_news_graph_review_ties.py` reproduisait ce problème sans
modifier le lecteur. La correction devait préserver les versions, leurs
horloges et les éventuels rejets ultérieurs, avec un départage déterministe
de l'état de revue. Elle a été **versionnée dans le lecteur v2 ci-dessus** :
le module courant entre dans les empreintes des recettes scellées. Aucun
code figé, manifeste ou fait historique n'est modifié pour contourner le
problème. Cette réserve ne bloque pas les nouveaux articles, événements et
déclarations financières, ni leur conservation dans la base.

Utiliser les fichiers **`v8_qualified`** : le brouillon `v8` a été arrêté
par la validation des produits avant publication, sans activation ; ses
artefacts restent conservés pour audit. La préparation ne modifie pas le
code PFE et sa protection locale contre les verrous Windows n'a nécessité
aucun retry lors de ce lot.

Il reste **2 014 captures sans admission** dans le compteur, dont certaines
déjà examinées mais écartées ou en attente : ce n'est pas le nombre exact
de pages jamais lues. L'inventaire est réutilisé ; aucun nouveau téléchargement
par le pipeline, appel LSE, score FinBERT, embedding ou sidecar hourly.
Quatre pages publiques ont également été consultées sans remplacer les
archives. Les 7 060 candidats IA restent hors features. **135/142 actions**
signifie au moins une association vérifiée, pas une année de news complète.
Les sept actions encore sans association ne changent pas. Revue de
l'assistant ≠ validation humaine indépendante ou certification historique.

```powershell
$py = ".\.cache\pfe-hourly-venv\Scripts\python.exe"
$config = "configs/data/active/us_news_research_review_v8_qualified.json"
$reviews = "configs/data/active/us_news_research_reviews_v8_qualified.json"
$checkpoint = "data/derived/pfe-news/20251014-20261014-research-v8-qualified/checkpoints/4bcd83050aacf666"

& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage inventory --resume
& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage prepare --checkpoint $checkpoint --reviews $reviews --resume
& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage publish --checkpoint $checkpoint --reviews $reviews --resume --check-only
& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage publish --checkpoint $checkpoint --reviews $reviews --resume
```

La reprise conserve le même snapshot. Le compteur historique `new_articles`
du rapport vaut 962 contre les 44 premiers articles ; le delta de ce lot
contre v7 est bien **267**. Les commandes des anciens lots ci-dessous sont
historiques ; ne pas les relancer pour remplacer une base plus récente.

## Lot précédent — v7 qualifié

| Élément | Avant | Après |
| --- | ---: | ---: |
| Articles admis | 495 | **739** |
| Faits revus | 590 | **851** |
| Actions avec association article–émetteur vérifiée | 135/142 | **135/142** |
| Preuves d'événements D | 483 | 727 |
| Relations économiques A | 82 | 93 |
| Déclarations financières C | 25 | 31 |
| Événements distincts | 482 | 726 |
| Publications avec heure explicite / jour seul | 366 / 129 | 587 / 152 |

**244 nouveaux articles, 261 nouveaux faits : 244 événements, onze preuves
relationnelles et six déclarations financières.** Le lot est plus de trois
fois plus grand que le précédent. Trente-quatre autres sources restent
explicitement exclues ou en attente ; ce chiffre ne désigne pas uniquement
des pages invalides. Aucun candidat IA n'est promu automatiquement.

Les événements comprennent **46 changements de direction, 72 annonces de
produits, onze résultats financiers, quatre guidances, dix acquisitions
annoncées ou finalisées, quinze événements réglementaires, un contentieux
et 85 autres annonces**. Les autres annonces incluent dividendes, emprunts,
rachats autorisés, ouvertures, engagements et opérations commerciales
courantes : leur présence n'établit aucune valeur prédictive. **61 événements
sont confirmés, 183 restent des plans annoncés.** Une annonce de produit ou
une prise de fonction future n'est pas une disponibilité ou une nomination
déjà effective.

### Interprétations et exclusions

- Quatre copies sont écartées avant publication : CVS Q3 2025, Duke Energy
  sur les coûts des data centers, Caterpillar/NVIDIA du 7 janvier et Cisco
  Unified Edge. Les originaux sont déjà présents sous d'autres URLs.
  Comparaison des titres et des publications du même émetteur le même jour,
  pas seulement des adresses. En revanche, les deux innovations Nike du
  23 octobre ou les deux opérations S&P Global du 28 juillet sont distinctes.
- Steel Dynamics annonce une prise de fonction de CEO au **1er janvier 2027** :
  `announced_plan`, pas changement effectif en août 2026. Même précaution
  pour les transitions Honeywell, Target, Caterpillar et Kimberly-Clark.
- Honeywell et AT&T sont vendeurs dans certaines annonces : `other`, sans
  les présenter comme acquéreurs. L'abandon de la poursuite d'AkzoNobel par
  Sherwin-Williams et Nippon Paint n'est pas une acquisition réalisée.
- La demande Medtronic de clearance 510(k) reste annoncée ; une demande
  n'est pas une autorisation. Les neuf publications Merck retenues portent
  des décisions réglementaires explicitement annoncées ; ce ne sont pas
  de simples résultats d'études. L'alias **MSD** est étayé par la source et
  conserve `issuer:MRK`, sans confusion avec Merck KGaA.
- Marriott/Lefay : annonce de coentreprise et clôture sont deux événements
  `other`. Aucun pourcentage de détention ni lien avec une personne morale
  supposée nommée Lefay n'est inventé.
- Georgia Power, FPL, OneSubsea, Leica et SRS ne deviennent pas automatiquement
  des événements de leur parent d'après une route IA. Les annonces avec
  parent explicitement nommé sont traitées séparément. Les sept actions
  sans association admise restent **ADI, AMAT, BRK-B, ETN, ISRG, JNJ, KLAC**.
- Certaines archives Qualcomm ne contiennent qu'un titre éditeur et ses
  métadonnées : seul ce niveau d'annonce est retenu, sans inventer le corps,
  un contrat client, sa valeur ou sa réalisation.

Les onze faits A comprennent **six preuves de relations existantes** :
IBM–OpenAI, PepsiCo–Google Cloud, deux annonces Cisco–NVIDIA,
Cisco–Supermicro et Kimberly-Clark–NFI Industries. Ce ne sont donc pas onze
nouvelles paires économiques indépendantes. Les **cinq preuves prévues**
concernent TI–NVIDIA, les trois paires de la future coentreprise AT&T/T-Mobile/
Verizon et le projet Raytheon–Avio. Ces cinq faits restent hors vue du graphe
actif. Raytheon est un acteur opérationnel distinct de RTX ; l'accord
préliminaire sur une usine ne prouve pas son ouverture. Google Cloud garde
l'identifiant déjà déclaré `issuer:alphabet`, sans certification d'actionnariat
historique. Aucun pourcentage de dépendance n'est déduit.

Sources illustratives : [IBM/OpenAI](https://www.prnewswire.com/news-releases/ibm-and-openai-bring-frontier-ai-to-cyber-defensehelping-enterprises-keep-pace-with-machine-speed-threats-302806843.html),
[PepsiCo/Google Cloud](https://www.prnewswire.com/news-releases/pepsico-deepens-ai-capabilities-with-google-cloud-302750381.html),
[MoU Raytheon/Avio](https://www.prnewswire.com/news-releases/rtxs-raytheon-avio-sign-mou-to-establish-new-solid-rocket-motor-facility-in-the-us-302609316.html),
[décision européenne KEYTRUDA](https://www.merck.com/news/european-commission-approves-keytruda-pembrolizumab-as-part-of-a-treatment-regimen-for-adults-with-resectable-locally-advanced-head-and-neck-squamous-cell-carcinoma-la-hnscc-expressing-pd-l1/).
Les preuves opérationnelles restent les captures archivées, pas une réécriture
du passé à partir des pages actuelles.

Les six faits C séparent **cinq résultats publiés et une guidance** :

- AEP : BPA GAAP de **1,61 et 1,31 dollar**, pas BPA opérationnel de 1,64 et
  1,36. Guidance opérationnelle **6,15–6,45**, non-GAAP, sans midpoint ni
  confusion avec les résultats publiés ou un consensus d'analystes.
- Cisco : revenus trimestriels de **15,8 et 17,3 milliards de dollars**, pas
  revenus hyperscalers, revenus AI ou revenus annuels. Les fins de périodes
  **25 avril et 25 juillet 2026** sont explicitement citées.
- Kimberly-Clark : BPA dilué attribuable de **1,04 dollar**, pas BPA ajusté
  de 2,12 ni BPA des activités poursuivies de 1,22. Les périodes absentes de
  la courte preuve restent nulles. Les émissions obligataires, dividendes
  et autorisations de rachat ne sont pas du chiffre d'affaires.

Six événements réglementaires portent un produit littéralement cité ; trois
ouvertures Ross portent une magnitude de **17, 47 et 51 magasins**. Une
magnitude en magasins n'est pas un montant financier.

### Artefacts et vérification du lot v7

Configuration : `configs/data/archive/us_news_research_review_v7_qualified.json`.
Revues : `configs/data/archive/us_news_research_reviews_v7_qualified.json`.
Checkpoint : `data/derived/pfe-news/20251014-20261014-research-v7-qualified/checkpoints/8a43a875ea4bc496/`.
Snapshot du lot v7 : **`snapshots/f2c8738e4da94b08`** dans la base `research-v1`.
Empreinte du manifest :
`f29115dbf6810d79be15d91faca91794c90ba8274df1fc4411457e4b24b58b32`.

**85 tests passent.** Audit des **739 SourceDocuments et 1 702 versions
d'extraction/revue** ; toutes les preuves sont revalidées par PFE. Les
495 articles parents, 1 180 versions de faits, horloges d'association et
identifiants d'événement sont inchangés. Les cinq relations prévues sont
absentes de la vue active ; les six preuves de relations existantes y sont
accessibles. Toutes les tables historiques au 13 octobre 2026 restent vides.
Les six scripts figés de collecte/features gardent leurs empreintes.
Compte rendu séparé :
`data/derived/pfe-news/20251014-20261014-research-v7-qualified/validation-v7.json` ;
il référence ce snapshot précis et ne modifie pas son manifest scellé.

Utiliser les fichiers **`v7_qualified`**. L'essai `v7` sans suffixe a été
arrêté avant activation pour un mauvais format des notes de qualification ;
ses artefacts de travail sont conservés, il ne constitue pas un lot publié.
Un verrou Windows transitoire a ensuite nécessité une reprise locale de la
préparation ; aucun fichier scellé ni code PFE n'a été modifié.

Il reste **2 281 captures sans admission** dans le compteur de reprise : ce
n'est pas le nombre exact de pages jamais lues, car des sources déjà revues,
doublons et attributions incertaines y restent. L'inventaire scellé est
réutilisé ; **aucun téléchargement supplémentaire par le pipeline, appel LSE,
score FinBERT, embedding ou sidecar hourly**. Quatre pages publiques ont
également été consultées pour contrôle, sans remplacer les archives.
Les 7 060 candidats IA restent exclus des features. La couverture de 135/142
signifie au moins une association vérifiée, **pas une année de news complète**.
La revue de l'assistant n'est ni validation humaine indépendante ni
certification de disponibilité historique.

```powershell
$py = ".\.cache\pfe-hourly-venv\Scripts\python.exe"
$config = "configs/data/archive/us_news_research_review_v7_qualified.json"
$reviews = "configs/data/archive/us_news_research_reviews_v7_qualified.json"
$checkpoint = "data/derived/pfe-news/20251014-20261014-research-v7-qualified/checkpoints/8a43a875ea4bc496"

& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage inventory --resume
& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage prepare --checkpoint $checkpoint --reviews $reviews --resume
& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage publish --checkpoint $checkpoint --reviews $reviews --resume --check-only
& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage publish --checkpoint $checkpoint --reviews $reviews --resume
```

La reprise conserve le même snapshot sans nouvelle extraction. Le champ
historique `new_articles` du rapport vaut 695, cumul contre les 44 premiers
articles ; le delta du présent lot contre v6 est bien **244**.

## Lot précédent — v6 corrigé

| Élément | Avant | Après |
| --- | ---: | ---: |
| Articles admis | 416 | **495** |
| Faits revus | 495 | **590** |
| Actions avec association article–émetteur vérifiée | 135/142 | **135/142** |
| Preuves d'événements D | 404 | 483 |
| Relations économiques A | 78 | 82 |
| Déclarations financières C | 13 | 25 |
| Événements distincts | 403 | 482 |
| Publications avec heure explicite / jour seul | 297 / 119 | 366 / 129 |

**79 nouveaux articles, 95 nouveaux faits : 79 événements, 12 déclarations
financières et quatre relations.** Les événements comprennent 57 résultats
financiers, quatre guidances, trois changements de direction, deux lancements
de produits, une acquisition annoncée, une décision réglementaire et onze
autres annonces. Soixante-dix sont confirmés et neuf restent des plans
annoncés. Cinq portent des produits explicitement cités.

Les données financières séparent **huit résultats publiés et quatre
fourchettes de guidance**, jamais renommées consensus d'analystes. Exemples
de contrôles effectués :

- Prologis : BPA dilué de **1,05 dollar**, pas Core FFO de 1,50 ou FFO
  hors promote income de 1,52. La fin de période **31 mars 2026** figure
  explicitement dans la courte preuve.
- Lowe's : BPA dilué publié de **2,90 dollars**, pas BPA ajusté de 3,03,
  ni résultat net de 1,6 milliard. Les dates de période absentes de l'extrait
  restent nulles, même si le communiqué complet les contient ailleurs.
- ConocoPhillips : BPA publié de **1,17 dollar**, pas BPA ajusté de 1,02.
- RTX et Lockheed Martin : ventes trimestrielles, pas bénéfice ni total annuel.
- Oracle : revenus totaux du trimestre, pas seuls revenus cloud ni obligations
  de performance restantes. Le libellé `Q1 FY27` est conservé sans en déduire
  une date de clôture. Une croissance de 30 % sans comparaison annuelle
  explicite dans la courte preuve n'alimente pas `growth_rate_yoy`.
- Steel Dynamics : les quatre guidances de BPA conservent leurs bornes
  **1,65–1,69**, **2,73–2,77**, **3,51–3,55** et **5,34–5,38**. Aucun
  midpoint, aucun résultat réalisé ou surprise par rapport à un consensus
  inventé.

Les nouvelles relations sont **trois prévues** — AT&T–Global Infrastructure
Partners, AT&T–CPP Investments, SLB–Shell — et **une terminée**, Merck–Dr. Falk
Pharma. Le corps Merck explique que l'accord met fin au contrat de
codéveloppement/cocommercialisation via Prometheus BioSciences. Le mot
« accord » dans le titre n'en fait donc pas une nouvelle collaboration active.
Aucune de ces quatre relations ne figure dans la vue des arêtes actives.

Autres réserves de la revue :

- La coentreprise fibre AT&T annonce une clôture attendue au premier
  semestre 2027 ; elle n'est pas réputée déjà finalisée en octobre 2026.
- Honeywell est **vendeur** de Warehouse and Workflow Solutions. L'événement
  reste `other`, sans présenter Honeywell comme l'acquéreur.
- Les annonces de résultats cliniques Amgen et Merck restent des événements
  d'étude, pas des approbations réglementaires ni des lancements commerciaux.
- Une annonce Goldman Sachs affiche le **1er juillet 2026** mais son corps
  annonce la nomination au **3 septembre 2026** : source tenue hors admission.
- Les copies syndiquées P&G et un résumé Thermo Fisher ne sont pas ajoutés
  comme nouveaux événements lorsque la publication originale est retenue.
  Un article Delta proposé pour AXP ne devient pas automatiquement une news
  American Express.
- Le contrôle contre les articles parents a repéré le communiqué
  Merck/Gilead du **8 juin 2026**, déjà présent sous une autre URL : exclu du
  lot final. En revanche, les résultats SLB et son acquisition de logiciels,
  publiés le même jour, restent deux événements distincts ; même règle pour
  Merck/Falk et le financement Merck/Blackstone. Une date commune ne suffit
  pas à déclarer un doublon.

### Artefacts et vérification du lot v6 corrigé

Configuration : `configs/data/archive/us_news_research_review_v6_corrected.json`.
Revues et exclusions : `configs/data/archive/us_news_research_reviews_v6_corrected.json`.
Checkpoint : `data/derived/pfe-news/20251014-20261014-research-v6-corrected/checkpoints/d960dadb1ce0661f/`.
Snapshot du lot v6 : `snapshots/6c089169a35ca9d6` dans la base `research-v1`.

Le premier essai v6, `snapshots/ea4bbb2bd6ff392b`, contenait ce doublon
Merck/Gilead. Il est **retiré, pas actif**, et conservé pour audit. Le parent
validé v5 a été restauré avant publication du lot corrigé ; aucun artefact
n'a été supprimé. La trace est dans
`data/derived/pfe-news/20251014-20261014-research-v6/correction-receipt.json`.
Utiliser les fichiers `v6_corrected`, pas le brouillon `v6`.

**79 tests passent.** Audit des 495 SourceDocuments, des **1 180 versions**
d'extraction/revue et de toutes les preuves PFE. Les faits du parent v5,
leurs horloges, documents et identifiants d'événement sont inchangés. Les
fourchettes n'ont pas de valeur centrale ; les relations prévues/terminées
restent hors vue active. Les tables historiques au 13 octobre 2026 restent
vides. Les scripts figés de collecte/features conservent leurs empreintes.

Il reste **2 525 captures sans admission** dans le compteur de reprise.
Cela inclut des sources déjà examinées mais écartées ou mises en attente :
ce n'est pas un décompte exact des pages jamais lues. Les sept actions encore
sans association admise ne changent pas. L'inventaire scellé est réutilisé ;
aucun nouveau téléchargement, appel LSE, score FinBERT, embedding ou sidecar
hourly. Les 7 060 candidats IA restent exclus des features et la revue de
l'assistant ne vaut pas validation humaine indépendante ni certification
de disponibilité historique.

```powershell
$py = ".\.cache\pfe-hourly-venv\Scripts\python.exe"
$config = "configs/data/archive/us_news_research_review_v6_corrected.json"
$reviews = "configs/data/archive/us_news_research_reviews_v6_corrected.json"
$checkpoint = "data/derived/pfe-news/20251014-20261014-research-v6-corrected/checkpoints/d960dadb1ce0661f"

& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage inventory --resume
& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage prepare --checkpoint $checkpoint --reviews $reviews --resume
& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage publish --checkpoint $checkpoint --reviews $reviews --resume --check-only
& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage publish --checkpoint $checkpoint --reviews $reviews --resume
```

La reprise retourne le même snapshot. Le champ historique `new_articles`
du rapport vaut 451, cumul contre les 44 premiers articles ; le delta de ce
lot contre v5 est bien **79**. Les sections suivantes décrivent les lots
précédents, pas le pointeur actuellement actif.

## Lot précédent — v5

| Élément | Avant | Après |
| --- | ---: | ---: |
| Articles admis | 318 | **416** |
| Faits revus | 385 | **495** |
| Actions avec association article–émetteur vérifiée | 135/142 | **135/142** |
| Preuves d'événements D | 306 | 404 |
| Relations économiques A | 66 | 78 |
| Déclarations financières C | 13 | 13 |
| Événements distincts | 305 | 403 |
| Publications avec heure explicite / jour seul | 210 / 108 | 297 / 119 |

**98 nouveaux articles, 110 nouveaux faits : 98 événements et 12 relations.**
Ce lot densifie les actions déjà représentées ; il n'ajoute pas de nouvelle
action à la couverture. Les sept actions encore sans association admise et
les sources primaires repérées restent détaillées dans la section v4.

Répartition des nouveaux événements : 38 lancements de produits, 36
acquisitions, cinq décisions ou procédures réglementaires, un contentieux,
une révision de guidance, un changement de direction et 16 autres annonces.
**59 sont confirmés et 39 restent des plans annoncés.** Trente-quatre
événements portent des produits explicitement cités ; deux gardent une
magnitude avec son unité, sans assimilation à un résultat financier réalisé.

Les nouvelles relations incluent ADNOC–SLB, Costco–Instacart, les trois
paires de la coentreprise AT&T–T-Mobile–Verizon, Realty Income–Cloud Capital,
Prologis–La Caisse, Caterpillar–PROPWR/American Intelligence & Power/Boyd CAT,
eBay–Condé Nast et Netflix–MLB. **Cinq sont existantes et sept prévues**.
Les sept relations prévues sont absentes de la vue des arêtes actives.
Une annonce multilatérale n'est pas transformée en liens avec chaque
actionnaire ou société mère supposée.

### Corrections et limites de la revue

- **Amazon Leo** : publication originale au 10 février 2026, mais le corps
  comporte une mise à jour explicite du 12 annonçant le lancement réussi.
  Le titre actuel est donc tenu hors admission : pas de lancement réussi
  daté du 10 ni de titre révisé envoyé à FinBERT à cette date. La capture
  reste conservée et la réserve figure dans les notes de qualification.
- **Cisco–WideField** : le titre initial annonce une intention d'acquisition.
  Une mise à jour du 31 juillet annonce la finalisation. Seule l'intention
  est retenue pour la publication du 18 juin ; le corps complet n'est pas
  déclaré historiquement disponible à cette date.
- **IBM–Confluent, Capital One–Brex, eBay–Depop** : annonces et finalisations
  ont des documents et dates distincts. Aucun remplacement rétroactif du
  premier événement par la connaissance du second.
- **Kimberly-Clark–Kenvue** : l'approbation des actionnaires n'est pas une
  finalisation de l'acquisition. **Dominion Energy** dépose des accords
  pour approbation du régulateur : l'approbation n'est pas réputée acquise.
- **SLB–ADNOC** : le corps confirme un déploiement initial dans huit champs,
  pas un déploiement déjà réalisé dans les 25 annoncés à terme.
- **Air Products** : les clients semiconducteurs anonymes ne sont pas
  identifiés arbitrairement comme TSMC, Samsung ou une autre société.
- **Realty Income** : la valeur d'actifs de la coentreprise n'est ni le prix
  d'une acquisition entièrement réalisée ni un revenu de l'émetteur. Le
  co-investisseur anonyme n'obtient pas une identité inventée.
- **BlackRock/BUIDL** : citer le fonds dans un accord entre d'autres parties
  ne suffit pas à créer une relation commerciale directe BlackRock. Cette
  source reste hors sélection du lot, comme une page produit Xfinity dont
  l'attribution n'a pas été revue ici.
- Les citations allemandes eBay–Condé Nast restent en allemand ; une
  traduction de l'assistant ne remplace pas la preuve originale.

Ces exclusions ne signifient pas « aucune news ». Elles évitent de combler
un NaN par une identité, un statut ou une date non établis. Les 7 060
candidats IA restent tous `feature_eligible=False`. Les preuves sont revues
par l'assistant, pas par un validateur humain indépendant. Aucun score
FinBERT, embedding, sidecar hourly ni nouvelle feature calculée dans ce lot.

### Artefacts et vérification du lot v5

Configuration : `configs/data/archive/us_news_research_review_v5.json`.
Revues et exclusions : `configs/data/archive/us_news_research_reviews_v5.json`.
Checkpoint : `data/derived/pfe-news/20251014-20261014-research-v5/checkpoints/6006c6f7768d262e/`.
Snapshot actif : `snapshots/1d4f0f95144f8f37` dans la base `research-v1`.

Il reste **2 604 captures à revoir sur le fond**. L'inventaire scellé est
réutilisé sans reparsing et le lot n'émet aucune requête réseau, aucun appel
LSE, aucune inférence GPU. Les refus d'accès et les sources hors collecteur
ne sont pas requalifiés comme pages lues.

```powershell
$py = ".\.cache\pfe-hourly-venv\Scripts\python.exe"
$config = "configs/data/archive/us_news_research_review_v5.json"
$reviews = "configs/data/archive/us_news_research_reviews_v5.json"
$checkpoint = "data/derived/pfe-news/20251014-20261014-research-v5/checkpoints/6006c6f7768d262e"

& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage inventory --resume
& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage prepare --checkpoint $checkpoint --reviews $reviews --resume
& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage publish --checkpoint $checkpoint --reviews $reviews --resume --check-only
& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage publish --checkpoint $checkpoint --reviews $reviews --resume
```

**75 tests passent.** Audit des 416 SourceDocuments, des 990 versions
d'extraction/revue et des preuves PFE ; tous les faits antérieurs, leurs
horloges et les identifiants d'événement sont conservés. Le lecteur arrêté
au 13 octobre 2026 renvoie toujours des tables vides. Les six scripts figés
de collecte/features conservent leurs empreintes ; la reprise ne crée pas
de nouveau snapshot.

Les deltas ci-dessus sont calculés contre le parent v4. Le champ historique
`new_articles` du rapport reste cumulatif par rapport aux 44 articles initiaux
(372 ici), pas un compteur des seuls 98 ajouts v5.

## Lot précédent — v4

| Élément | Avant | Après |
| --- | ---: | ---: |
| Articles admis | 262 | **318** |
| Faits revus | 286 | **385** |
| Actions avec association article–émetteur vérifiée | 134/142 | **135/142** |
| Preuves d'événements D | 250 | 306 |
| Relations économiques A | 23 | 66 |
| Déclarations financières C | 13 | 13 |
| Événements distincts | 249 | 305 |
| Publications avec heure explicite / jour seul | 168 / 94 | 210 / 108 |

**56 nouveaux articles, 99 nouveaux faits : 56 événements et 43 relations.**
Parmi ces relations : **19 existantes et 24 prévues**, dont deux possibles
seulement, issues de mémorandums exploratoires. Aucune des 24 relations
prévues n'apparaît dans la vue des arêtes actives. Les faits ne donnent pas
de poids de dépendance économique et n'ajoutent pas automatiquement des
arêtes au graphe économique principal.

Exemples revus : Microsoft–OpenAI, Salesforce–Google, CVS–Google Cloud,
3M–Microsoft, IBM–Groq, Qualcomm–Amazon/Meta/Apple, Micron–Ford/General Motors,
SLB–Chevron/TotalEnergies, Emerson–Enagás, Comcast–Equinix/Fastly et
Thermo Fisher–Datavant. Les citations originales et les champs sont dans
`configs/data/archive/us_news_research_reviews_v4.json`.

Points de contrôle supplémentaires :

- La licence Apple–Qualcomm renouvelée est annoncée en septembre 2026,
  mais sa prise d'effet est **le 1er avril 2027**. Elle reste prévue ; la
  relation ancienne n'est pas réécrite.
- SLB–Liberty est une alliance à former. Les mémorandums SLB–Qualcomm et
  Lockheed Martin–GM Defense ne deviennent pas des contrats de fourniture
  déjà exécutés.
- Stryker–CMR inclut un investissement soumis à conditions et une option
  d'acquisition future, pas un rachat déjà finalisé.
- Les publications annonçant puis finalisant Honeywell–Johnson Matthey et
  Merck–Terns restent des événements distincts à leurs dates respectives.
  La finalisation ultérieure ne transforme pas l'annonce passée en fait
  déjà accompli.
- Pour Enagás, le corps confirme l'utilisation du logiciel Emerson : une
  relation fournisseur existante est étayée, sans pourcentage de dépendance.
- GM Defense et Cadillac Formula 1 Team restent des contreparties séparées,
  sans attribution implicite à l'action General Motors.
- Plusieurs pages Qualcomm livrent seulement un intitulé exploitable. Les
  champs retenus restent limités à ce qu'il soutient ; aucun montant,
  volume, calendrier de livraison ou détail technique n'en est déduit.

**Mondelēz International** obtient une première association directe depuis
le corps du communiqué sur Toblerone à Berne. La marque seule n'est pas
utilisée comme raccourci vers le ticker. Le montant annoncé en 2025 n'est
pas transformé en nouvel investissement réalisé à la publication de mars 2026.

Reste sans association admise : **ADI, AMAT, BRK-B, ETN, ISRG, JNJ, KLAC**.
Des publications primaires ont été retrouvées via le web pour poursuivre
leur qualification. Elles ne sont pas comptées dans les 318 articles :
une page inspectée dans le navigateur ne constitue pas encore une capture
PFE enregistrée avec sa preuve et son horloge de réception.

| Action | Source primaire repérée, non encore admise |
| --- | --- |
| ADI | [CodeFusion Studio 2.0, communiqué émetteur distribué par PR Newswire](https://www.prnewswire.com/news-releases/analog-devices-unveils-codefusion-studio-2-0-to-simplify-and-accelerate-embedded-ai-development-302601417.html) |
| AMAT | [Résultats Q4 et exercice 2025, relations investisseurs](https://investors.appliedmaterials.com/news-releases/news-release-details/applied-materials-announces-fourth-quarter-and-fiscal-year-2025) |
| BRK-B | [Communiqué de résultats du 1er novembre 2025, PDF original](https://www.berkshirehathaway.com/news/nov0125.pdf) |
| ETN | [Accord d'acquisition de Boyd Thermal, communiqué Eaton](https://www.eaton.com/us/en-us/company/news-insights/news-releases/2025/eaton-signs-agreement-to-acquire-boyd-thermal--expanding-solutio.html) |
| ISRG | [Résultats du troisième trimestre, relations investisseurs Intuitive](https://isrg.intuitive.com/news-releases/news-release-details/intuitive-announces-third-quarter-earnings-5) |
| JNJ | [Résultats Q3 2025 et perspectives de ventes, communiqué J&J](https://www.jnj.com/media-center/press-releases/johnson-johnson-reports-q3-2025-results-raises-2025-sales-outlook) |
| KLAC | [Résultats Q4 et exercice 2026, communiqué KLA distribué par PR Newswire](https://www.prnewswire.com/news-releases/kla-corporation-reports-fiscal-2026-fourth-quarter-and-full-year-results-302836739.html) |

La reprise **réutilise l'inventaire scellé v3**, sans reparcourir les milliers
de corps HTML ni faire de requête réseau. Ses anciennes classifications sont
identifiées comme telles ; la sélection du lot vérifie séparément la base
parente actuelle pour interdire les doublons. Il reste **2 702 captures à
revoir sur le fond**, ainsi que les sources inaccessibles ou hors collecteur.

Configuration : `configs/data/archive/us_news_research_review_v4.json`.
Checkpoint : `data/derived/pfe-news/20251014-20261014-research-v4/checkpoints/0f81dd6e04ab20e7/`.
Snapshot actif : `snapshots/1e5d2de06b006458` dans la base `research-v1`.

```powershell
$py = ".\.cache\pfe-hourly-venv\Scripts\python.exe"
$config = "configs/data/archive/us_news_research_review_v4.json"
$reviews = "configs/data/archive/us_news_research_reviews_v4.json"
$checkpoint = "data/derived/pfe-news/20251014-20261014-research-v4/checkpoints/0f81dd6e04ab20e7"

& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage inventory --resume
& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage prepare --checkpoint $checkpoint --reviews $reviews --resume
& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage publish --checkpoint $checkpoint --reviews $reviews --resume --check-only
& $py scripts/pfe/news/review_us_news_batch.py --config $config --stage publish --checkpoint $checkpoint --reviews $reviews --resume
```

Audit : **71 tests passent**, 318 SourceDocuments et 770 versions
d'extraction/revue validés. Tous les faits antérieurs, leurs preuves, leurs
horloges et les identifiants d'événement sont conservés. La reprise retourne
le même snapshot. Les sept mille candidats IA restent exclus des features ;
aucune inférence FinBERT, aucun sidecar hourly et aucun backdating historique.

Les sections suivantes conservent les résultats et commandes du lot v3.

## Premier lot de revue publié — v3

| Élément | Avant | Après |
| --- | ---: | ---: |
| Articles admis | 203 | **262** |
| Faits revus | 211 | **286** |
| Actions avec association article–émetteur vérifiée | 96/142 | **134/142** |
| Preuves d'événements D | 191 | 250 |
| Relations économiques A | 8 | 23 |
| Déclarations financières C | 12 | 13 |
| Événements distincts | 190 | 249 |
| Publications avec heure explicite / jour seul | 140 / 63 | 168 / 94 |

**59 nouveaux articles, 75 nouveaux faits : 59 événements, 15 relations et
une déclaration financière.** Les revues portent sur les champs explicitement
présents dans de courts extraits originaux. Elles sont réalisées par
l'assistant, **pas par un validateur humain indépendant**.

Les 38 nouvelles actions couvertes sont : AMT, BAC, BIIB, BKNG, BLK, CL, CRM,
CSX, CVX, DHR, ELV, EXC, GE, GIS, GME, HUM, LIN, MO, MS, MSTR, NEM, NOC, NSC,
NUE, OXY, PEP, PNC, PSA, REGN, SBUX, SCHW, SYK, UNP, VLO, WFC, WMB, WMT et YUM.

À la fin de ce lot, il reste **ADI, AMAT, BRK-B, ETN, ISRG, JNJ, KLAC et MDLZ** sans association
article–émetteur admise. Cela ne signifie pas qu'ils n'ont pas de news :
refus d'accès, pages vides ou de maintenance, attribution à une filiale non
établie et sources insuffisantes restent des données manquantes.

## Inventaire des liens : ce qui a réellement été vérifié

Le catalogue contient **5 469 URLs**. Deux collectes bornées couvrent les
**5 139 URLs HTML** sélectionnables : 288 dans le premier lot et 4 851 dans
l'extension. Les **330 autres liens**, dont 36 identifiés PDF, nécessitent
une qualification distincte ; ils ne sont pas présentés comme lus.

L'inventaire v3 parcourt tous les résultats des deux collectes, vérifie leurs
manifests et les empreintes des corps conservés, puis extrait texte, titre,
métadonnées et contextes de dates. Il ne valide pas automatiquement les
affirmations de l'IA.

| État de l'inventaire, avant sélection du nouveau lot | Nombre |
| --- | ---: |
| URLs inventoriées | 5 139 |
| Captures HTML conservées par les deux collectes | 2 988 |
| Sources déjà admises dans la base parente | 177 |
| Publication qualifiée, affirmation encore à revoir | 1 291 |
| Publication ou contenu à examiner | 1 526 |
| Non capturées et non déjà admises | 2 145 |

Les quatre derniers états partitionnent les 5 139 entrées. Le compteur
« captures HTML » est distinct : certaines sources déjà admises ont été
réutilisées depuis un précédent archivage, sans nouvelle capture dans ces
deux collectes.

Après admission du lot : **2 758 captures restent en attente de revue
manuelle**, 177 sources sont réutilisées depuis la base parente, 59 sont
nouvellement admises, 373 sont indisponibles et 1 772 restent suspendues après
échecs de leur hôte. « Toutes inventoriées » ne signifie donc **pas toutes
lues et validées sur le fond**.

Ce lot n'a effectué **aucune requête réseau**, aucun appel LSE, aucune
inférence GPU. Les pages en échec ne sont pas contournées.

## Contrôles de contenu et de dates

La revue privilégie les actions encore non couvertes et quelques relations
commerciales explicites. Le tableau IA sert d'index, jamais de preuve.

- **Dates numériques américaines** : six en-têtes littéraux nécessitent
  le format explicitement revu `MM/DD/YYYY`. Ainsi `06/02/2026` pour Yum
  signifie le 2 juin, pas le 6 février. Sans revue du format, refus ; aucune
  heure n'est inventée et aucune métadonnée contradictoire n'est remplacée.
- **Documents SEC** : deux titres HTML génériques « Document » sont remplacés
  par les véritables en-têtes Biogen et Morgan Stanley, présents mot pour mot
  dans leur corps archivé. Les autres pages génériques restent exclues.
- **Linde** : la page comporte un résumé généré par IA. La preuve retenue
  vient du titre de la publication originale ; aucun nombre n'est extrait
  du résumé automatique.
- **Northrop Grumman** : le contrat cité porte sur 18 satellites et une
  valeur potentielle de 764 millions. Le total du programme réparti entre
  plusieurs industriels n'est pas attribué à Northrop ; une valeur
  potentielle n'est pas du chiffre d'affaires réalisé.
- **Morgan Stanley** : la déclaration financière retient les revenus du
  quatrième trimestre, **17,9 milliards de dollars**, pas le total annuel.
- **Acquisitions** : une annonce, une approbation des actionnaires et une
  finalisation sont distinctes. L'approbation Norfolk Southern–Union Pacific
  n'est pas une fusion réputée déjà finalisée.
- **Relations A** : négociations Air Products–Yara et lettre d'intention
  Micron–PSMC restent possibles et prévues ; Marriott–Sonder est terminée.
  Ces enregistrements ne créent pas des arêtes actives existantes.
- **Identités** : AWS est une contrepartie explicitement nommée, pas une
  attribution implicite à l'action AMZN. Une filiale ou une marque n'est pas
  assimilée automatiquement à sa société mère.

Les citations exactes, leur rattachement documentaire, les nombres, unités,
entités et schémas PFE sont revérifiés avant publication. La présence d'un
nombre dans une page ne suffit pas à lui attribuer une signification.

## Horloges, features et limites

Les **7 060 candidats IA restent tous `feature_eligible=False`**. Les 286
faits admis ne signifient ni 286 nouvelles colonnes, ni une couverture
exhaustive des news de l'année. Un article suffit à la métrique de couverture
par action ; cette métrique ne mesure pas la densité quotidienne du flux.

Le lot enrichit les événements, statuts, types, magnitudes et relations
susceptibles d'alimenter les features. Il ne matérialise pas encore de
sidecar hourly, de scores FinBERT ou d'embeddings. Les relations de cette
base restent distinctes du graphe économique principal.

Publication ancienne et connaissance historique certifiée restent distinctes.
Les captures et revues effectuées aujourd'hui conservent leurs horloges
réelles ; le lecteur historique au **13 octobre 2026** renvoie des tables
vides. Aucun remplissage rétroactif de NaN par une nouvelle information.
Les pages actuelles peuvent aussi contenir des éléments ajoutés après leur
publication initiale : leur corps complet n'est pas réputé historiquement
disponible.

## Artefacts, reprise et vérification

| Artefact | Chemin |
| --- | --- |
| Configuration de lot | `configs/data/archive/us_news_research_review_v3.json` |
| Revues explicites et extraits | `configs/data/archive/us_news_research_reviews_v3.json` |
| Inventaire découpé, repris sans reparsing | `data/derived/pfe-news/20251014-20261014-research-v3/inventory/` |
| Checkpoint publié | `data/derived/pfe-news/20251014-20261014-research-v3/checkpoints/e81c4dbf2796ae65/` |
| Snapshot actif | `data/derived/pfe-news/20251014-20261014-research-v1/snapshots/13ca9e877e73bf1f/` |

Le checkpoint précédent `b59aa8733c743244` est un brouillon non publié, avant
qualification des six en-têtes numériques. Il n'est pas la base active.

Reprise du lot publié, depuis PowerShell :

```powershell
$py = ".\.cache\pfe-hourly-venv\Scripts\python.exe"
$checkpoint = "data/derived/pfe-news/20251014-20261014-research-v3/checkpoints/e81c4dbf2796ae65"
$reviews = "configs/data/archive/us_news_research_reviews_v3.json"

& $py scripts/pfe/news/review_us_news_remaining.py --stage inventory --resume
& $py scripts/pfe/news/prepare_us_news_review.py --checkpoint $checkpoint --reviews $reviews --resume
& $py scripts/pfe/news/review_us_news_remaining.py --stage publish --checkpoint $checkpoint --reviews $reviews --resume --check-only
& $py scripts/pfe/news/review_us_news_remaining.py --stage publish --checkpoint $checkpoint --reviews $reviews --resume
```

Utiliser l'adaptateur de préparation ci-dessus, et non la préparation
générique : il conserve les qualifications explicites des dates et des
en-têtes. Un changement de revue exige un nouveau checkpoint ; ne pas
modifier un lot déjà scellé.

Vérification effectuée : **67 tests passent**. Audit des 262 SourceDocuments,
des **572 versions** d'extraction/revue, des manifests et des citations PFE ;
tous les faits antérieurs et leurs identifiants d'événement sont conservés.
Les six scripts de collecte/features figés conservent leurs empreintes.
La reprise ne doit ni créer un nouveau snapshot ni réécrire les preuves.
