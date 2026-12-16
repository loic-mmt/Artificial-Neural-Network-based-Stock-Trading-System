# GNN US : contreparties nommées et preuves plus anciennes

Je poursuis la [recherche v5](us-economic-gnn-research.md) avec un nouveau
delta : **29 sources primaires, 51 assertions et 19 mesures** dans la
[curation v4](../../../../configs/data/active/us_economic_gnn_v4.json). La production
est `economic-gnn-20251014-20261014-v6`, séparée des versions précédentes.

Périmètre inchangé : **14 octobre 2025 inclus au 14 octobre 2026 exclu**,
142 actions, 525 136 lignes hourly et 56 colonnes numériques. Les nouvelles
mesures enrichissent les tables longues ; ce ne sont pas 19 colonnes de
plus. Aucun appel LSE, entraînement ou recalcul des options/OHLCV/PFE.

## Les neuf anciens trous de réseau nommé

| Ticker | Preuves retenues et publication | Ce que la preuve ne dit pas |
| --- | --- | --- |
| ABT | Intégration Omnipod/Libre en Australie dans les [résultats Insulet](https://www.sec.gov/Archives/edgar/data/1145197/000114519725000037/podd2025-06x30ex991.htm), 07/08/2025 ; [lancement Espagne](https://investor.insulet.com/news/news-details/2026/Insulet-Accelerates-Global-Growth-with-Launch-of-Omnipod-5-and-Omnipod-Discover-in-Spain-Expanding-Access-to-Tubeless-Diabetes-Technology/default.aspx), 06/07/2026 | Compatibilité effectivement proposée, pas exclusivité ni volume d'achat entre les entreprises. |
| APD | [Premier remplissage hydrogène NASA](https://investors.airproducts.com/news-releases/news-release-details/air-products-successfully-completes-first-liquid-hydrogen-fill), 21/08/2025 ; [nouveau contrat NASA](https://www.nasa.gov/news-release/nasa-awards-liquid-hydrogen-supply-contracts/), 21/11/2025 | Titre/date du premier communiqué accessibles, corps lié bloqué : aucun détail de quantité ajouté depuis ce seul titre. Le nouveau plafond APD n'est ni du CA réalisé ni le total APD + Plug Power. |
| COF | Dépendance AWS dans le [10-K FY2025](https://investor.capitalone.com/static-files/0f92d64a-245b-4497-bc95-5433235d84cc), déposé le 19/02/2026 ; [récompenses utilisables chez Amazon](https://www.capitalone.com/learn-grow/money-management/use-capital-one-rewards-at-amazon/), 12/02/2026 | AWS fournisseur de Capital One, avec exception d'intégration Discover. Le programme de récompenses ne fait pas de Capital One l'émetteur des cartes co-brandées Amazon. |
| GIS | JV CPW avec Nestlé : [notice légale](https://www.nestle-cereals.com/global/cookies-policy), mise à jour le 12/08/2025 ; [confirmation General Mills](https://www.generalmills.com/news-and-stories/press-releases/general-mills-names-dana-mcnabb-chief-operating-officer), 06/05/2026 ; [note 5 FY2026](https://www.sec.gov/Archives/edgar/data/40704/000162828026046466/R15.htm), déposée le 01/07/2026 | Capital des JV, revenus des JV et revenus consolidés GIS ne sont pas interchangeables. La notice actuelle n'est pas une archive historique certifiée. |
| ISRG | [10-Q T2 2025, note 2](https://www.sec.gov/Archives/edgar/data/1035267/000103526725000192/isrg-20250630.htm), déposé le 23/07/2025 : Fosun Pharma, JV Shanghai et Hong Kong | Contrôle majoritaire confirmé ; pourcentage exact non donné dans le passage. Mesure qualitative, pas 51 % inventé. |
| NKE | NikeSKIMS : [première collection](https://about.nike.com/en/newsroom/releases/nikeskims-first-collection-official-film-images), 22/09/2025 ; [collection printemps 2026](https://about.nike.com/en-GB/newsroom/releases/nikeskims-debuts-first-head-to-toe-system-of-dress-with-the-spring-26-collection), 27/01/2026 | Co-développement de produits, pas seulement sponsoring. Ni JV juridique 50/50, ni ventes futures supposées réalisées. |
| PSA | [10-Q T2 2025](https://www.sec.gov/Archives/edgar/data/1393311/000139331125000120/psa-20250630.htm), déposé le 30/07/2025 : Shurgard ; [accord data science avec Welltower](https://investors.publicstorage.com/news-events/press-releases/news-details/2026/Public-Storage-and-Welltower-Announce-Strategic-Data-Science-Partnership-to-Advance-Application-of-AI-in-Real-Estate-Investing/default.aspx), 01/03/2026 | ≈35 % du capital Shurgard, distinct des redevances de marque. Collaboration Welltower existante, pas licence déjà déployée partout ni gains réalisés. |
| SPG | [Netflix House ouvert à King of Prussia](https://about.netflix.com/en/news/how-netflix-house-philadelphia-is-opening-the-doors-to-new-opportunities), 13/11/2025 ; [confirmation Simon](https://investors.simon.com/news-releases/news-release-details/holidays-start-themalltm), 24/11/2025 | Relation d'hébergement commercial confirmée ; termes de bail, loyer et poids économique non publiés ici. Deux preuves ne créent pas deux voisins Netflix. |
| UNH | Accords réseau de quatre ans : [Frye](https://www.fryemedctr.com/news/2025/06/02/frye-regional-medical-center-and-unitedhealthcare-reach-new-agreement) et [Rutherford](https://www.myrutherfordregional.com/news/2025/06/02/rutherford-regional-health-system-and-unitedhealthcare-reach-new-agreement), 02/06/2025 ; [accord international avec Cigna](https://newsroom.cigna.com/cigna-healthcare-international-health-global-health-benefits-announces-exclusive-agreement-with-unitedhealthcare-global), 29/09/2026 | Prestataires dans le réseau assuré, pas filiales. Date d'effet exacte des quatre ans inconnue. L'accord Cigna ne prouve pas le transfert achevé de tous les clients. |

Les liens conservent leur rôle et leur famille. Un réseau nommé peut relier
une entreprise à une filiale, un partenaire technique ou un concurrent ;
il ne signifie pas automatiquement un client ou un fournisseur.

Les dates de dépôt SEC sont attestées par les index officiels ; la curation
conserve leurs URL. Les empreintes des résumés rédigés ne sont pas présentées
comme celles d'archives intégrales des documents primaires.

## Autres enrichissements

Je cherche aussi des publications antérieures au pilote, plutôt que de
remplir uniquement son dernier mois avec des preuves de 2026.

| Ticker(s) | Preuve retenue et publication | Limite conservée |
| --- | --- | --- |
| DUK | [Arrangement de turbines GE Vernova](https://news.duke-energy.com/releases/duke-energy-and-ge-vernova-announce-significant-arangement-for-gas-turbines-and-associated-equipment), 24/04/2025 | Jusqu'à 11 unités envisagées, pas 11 installées. GE Vernova n'est pas GE Aerospace. |
| EQIX / NVDA | [Résultats Equinix T1](https://newsroom.equinix.com/2025-04-30-Equinix-Reports-First-Quarter-2025-Results), 30/04/2025 | Partenariat existant confirmé ; couverture annoncée du service DGX non assimilée à un déploiement terminé. |
| MCHP | [10-K FY2025](https://ir.microchip.com/sec-filings/all-sec-filings/content/0000827054-25-000077/0000827054-25-000077.pdf), déposé le 23/05/2025 : Arrow Electronics | Arrow = 10 % des ventes ; ensemble des distributeurs = 45 %. Le groupe agrégé n'est ni Arrow seul ni un nouveau nœud économique nommé. |
| NOC / RTX / LMT | [Contrat TACAMO publié par l'US Navy](https://www.navy.mil/Press-Office/News-Stories/Article/4022876/navy-awards-35b-contract-to-northrop-grumman-to-develop-successor-to-e-6b-mercu/), 07/01/2025 | ≈3,5 Md$ attribués au maître d'œuvre ; pas un CA réalisé, ni un montant attribuable aux sous-traitants. La republication d'avril ne rafraîchit pas artificiellement la preuve de janvier. |
| PH | [10-K FY2025](https://investors.parker.com/sec-filings/all-sec-filings/content/0000076334-25-000035/ph-20250630.htm), déposé le 22/08/2025 | Neuf concurrents aéronautiques nommés. Aucun contrat Boeing/Airbus inféré. Les ≈36 % à l'étranger sont attribués aux implantations vendeuses, pas à la destination finale des clients. |
| CME / Alphabet | [Google Cloud Universal Ledger](https://www.cmegroup.com/media-room/press-releases/2025/3/25/cme_group_will_introducetokenizationtechnologytoenhancecapitalma.html), 25/03/2025 | Intégration et tests terminés ; lancement commercial général non présumé. |
| MCO / MSFT | [Co-création recherche et risque](https://www.microsoft.com/en-us/microsoft-cloud/blog/financial-services/2025/06/16/4-ways-microsoft-copilot-empowers-financial-services-employees/), 16/06/2025 | Les gains d'efficacité d'autres entreprises cités dans l'article ne deviennent pas des mesures Moody's. |
| MMM | [Offre de réparation robotisée](https://news.3m.com/3M-is-innovating-to-deliver-end-to-end-automotive-solutions), 17/05/2025 ; [cas FANUC / Inovision / General Motors](https://www.fanucamerica.com/case-studies/first-ever-robotic-paint-repair-solution-on-a-moving-automotive-line), version mise à jour le 15/05/2026 | Offre de produit en 2025 sans clients déduits. Corps actuel FANUC utilisé à partir de mai 2026, pas rétrodaté à sa première publication de janvier 2025. |
| GILD | [Résultats T2 2025](https://investors.gilead.com/news/news-details/2025/Gilead-Sciences-Announces-Second-Quarter-2025-Financial-Results/default.aspx), 07/08/2025 : Kymera | Accord option/licence en oncologie. Les charges trimestrielles décrites comme principalement liées à cet accord ne donnent pas un paiement initial exact. |

## Montants et dates : points sensibles

Le contrat NASA APD comporte une base de deux ans au **1er décembre 2025**,
puis trois options annuelles. La fin encodée est celle de la base,
**1er décembre 2027**, pas une fin garantie en 2030. Les plafonds publiés
propres à APD sont ≈144,4 M$ et ≈36,5 millions de livres d'hydrogène ;
147,2 M$ correspond aux deux attributaires ensemble. Les plafonds ne
deviennent pas des ventes réalisées, des livraisons acquises ou des poids
d'arêtes comparables à un pourcentage de revenus.

General Mills publie deux participations à 50 % : CPW et Häagen-Dazs Japan,
au **31 mai 2026**. Leurs ventes à 100 % de 1 678,5 M$ et 341,7 M$ couvrent
les douze mois au **31 mars 2026**. Ni division automatique par deux, ni
affectation au chiffre d'affaires consolidé GIS, ni ventilation supposée
de pertes agrégées. Les deux observations de ventes restent attachées à
leurs propres entités et exclues de la topologie.

Les participations majoritaires Intuitive/Fosun restent du texte qualifié.
Un contrôle comptable ne fournit pas un pourcentage exact. La classification
actuelle des entreprises n'est toujours pas un historique sectoriel certifié.

## Résultat de la production v6

| Mesure | v5 | v6 |
| --- | ---: | ---: |
| Tickers observés au moins une fois sur l'année | 142 / 142 | 142 / 142 |
| Tickers observés en fin de pilote | 142 / 142 | 142 / 142 |
| Tickers avec réseau nommé au moins une fois | 133 / 142 | **142 / 142** |
| Tickers avec réseau nommé en fin de pilote | 133 / 142 | **142 / 142** |
| Faits économiques, toutes versions documentaires | 378 | 429 |
| Faits totaux, classifications et instruments compris | 803 | 854 |
| Mesures séparées par unité/dénominateur | 134 | 153 |
| Entités | 550 | 581 |
| Sidecars / features numériques / lignes | 142 / 56 / 525 136 | 142 / 56 / 525 136 |
| États documentaires calculés | 206 | 236 |
| Taille des Parquets hourly | 19,56 Mio | 19,95 Mio |
| Cellules NaN sur les 56 colonnes | 7 133 639 | **5 591 956** |
| Fraction de cellules NaN | 24,26 % | **19,02 %** |
| Historique de classification certifié | 0 / 142 | 0 / 142 |

V6 occupe exactement **20 923 839 octets** pour les sidecars hourly. L'audit
mesure **1 541 683 cellules NaN → valeur**, soit **21,61 % des NaN v5
retirés**, sans aucune transition valeur → NaN. Les masques étaient déjà
numériques ; leur passage de zéro à un n'est pas compté comme un NaN rempli.
Les barres observées augmentent de **34 370**, les barres avec réseau nommé
de **53 846** ; aucune barre précédemment observée n'est perdue.

Les plus grandes réductions par ticker sont DUK (**160 777** cellules),
MCHP (**146 927**), ISRG (**133 856**), EQIX (**133 644**) et PH (**128 613**).
Les preuves antérieures au pilote apportent donc des gains au-delà des neuf
anciens trous de réseau. Arrow ajoute notamment **3 926** valeurs dans chacun
des canaux nommés exact, borne basse et borne haute de part client.

Les huit canaux de parts clients représentent encore **4 140 850 NaN**,
soit environ **74 % des NaN restants**. Une partie est structurelle : mesure
exacte ou approximative, contrepartie nommée ou anonyme ne sont pas des
canaux à remplir tous simultanément. Leur rareté ne doit pas conduire à
inventer des poids d'exposition ni à confondre absence documentaire et zéro.

## Couverture sur l'année, pas seulement au dernier jour

Les **142 / 142** actions ont désormais un réseau nommé au moins une fois
et en fin de replay. Cela ne signifie pas 100 % des barres renseignées.
Parmi les neuf anciennes lacunes, sept ont maintenant un réseau nommé sur
toute leur grille ; **COF reste à 65,42 %** et **SPG à 90,51 %**. Une preuve
publiée en février ou novembre ne doit pas remplir les mois précédents.

Les prochaines recherches de continuité doivent notamment viser :

| Ticker | Fraction de barres avec réseau nommé v6 |
| --- | ---: |
| VLO | 19,05 % |
| MU | 20,15 % |
| MMM | 40,46 % |
| KMB | 41,24 % |
| CVS | 60,41 % |

Ces fractions décrivent la documentation disponible selon la politique de
replay, pas le taux d'activité économique réel des entreprises. Il faut
des preuves datées supplémentaires, pas supprimer les masques ou prolonger
artificiellement la validité d'une ancienne publication.

## Production et contrôle

Le parent v5 est lu avec son manifeste. Les anciens faits, mesures,
sources, identités, instruments et la file de revue sont conservés.
Les nouvelles réceptions portent leur horloge réelle ; aucune ne reçoit
une disponibilité historique fabriquée. Les doublons documentaires
renforcent une relation sans augmenter artificiellement ses degrés.

```powershell
.\.venv\Scripts\python.exe scripts\pfe\graph\build_us_economic_gnn.py `
  --base data/derived/pfe-us-hourly/economic-gnn-20251014-20261014-v5 `
  --curation configs/data/active/us_economic_gnn_v4.json `
  --output-dir data/derived/pfe-us-hourly/economic-gnn-20251014-20261014-v6 `
  --resume

.\.venv\Scripts\python.exe scripts\pfe\graph\validate_us_economic_gnn.py `
  --base data/derived/pfe-us-hourly/economic-gnn-20251014-20261014-v5 `
  --output-dir data/derived/pfe-us-hourly/economic-gnn-20251014-20261014-v6

.\.venv\Scripts\python.exe scripts\pfe\graph\audit_us_economic_gnn.py `
  --before data/derived/pfe-us-hourly/economic-gnn-20251014-20261014-v5 `
  --after data/derived/pfe-us-hourly/economic-gnn-20251014-20261014-v6 `
  --curation configs/data/active/us_economic_gnn_v4.json
```

Les paramètres explicites évitent de modifier les valeurs par défaut v5
ou le code numérique épinglé dans sa recette. `--resume` contrôle les
empreintes puis réutilise les sorties. Les audits sont lancés après
production, séquentiellement pour ne pas écrire simultanément le manifeste.

Les suites ciblées passent : **128 tests** dans l'environnement projet,
**99** dans l'environnement PFE, soit **175 cas distincts**. Les 23 nouveaux
cas contrôlent notamment les neuf contreparties, les dates de mesure,
les plafonds NASA, les parts Arrow, le contrôle Fosun qualitatif et la
non-rétrodatation de l'article FANUC.

Le contrôle réel `validation.json` passe : 142 sidecars float32, 525 136 clés
inchangées, aucune infinité, 24 comparaisons as-of directes, classes GOOG/GOOGL
identiques et historique strict masqué. À la décision du 13/10/2026 à 20 h UTC,
le graphe exporté compte **230 arcs** dans son filtre par défaut ; le
vocabulaire typé fixe conserve 240 identifiants de relation.

`audit/research.json` confirme que tous les faits, mesures, sources, entités,
instruments et les 38 lignes de revue hérités sont identiques. La reprise
complète conserve les **171 Parquets** sans réécriture ni recalcul. Les
empreintes des **175 fichiers** du manifeste et des six scripts PFE/options
figés sont vérifiées. La réception des nouvelles preuves est conservée à
`2026-10-15T23:08:19.674078+00:00`, pas rétrodatée aux publications.

## Ce qui reste à chercher

Un voisin documenté par ticker n'est pas un inventaire exhaustif. Les prochains
gains utiles sont la **continuité des preuves sur l'année**, les changements
et fins de relation, les contreparties nommées supplémentaires et leurs
poids économiques propres. Les pourcentages confidentiels ou non publiés
restent NaN. Les liens de recherche, concurrence et propriété ne remplacent
pas des commandes ou des recettes commerciales.

Le replay `publication_proxy` reste **exploratoire, non-PIT** : minuit
New York suivant la publication et expiration documentaire de 550 jours.
Les preuves actuelles n'autorisent aucun remplissage rétrospectif `strict`.
La date de dernière mise à jour d'une page actuelle ne certifie pas son
contenu à une date antérieure. Archives primaires complètes, historique
d'identité/classification et 38 anciennes lignes en attente restent à traiter.
