# Base relationnelle vérifiée pour création de features — photographie historique au 14 octobre 2025

## Périmètre, règles de validation et couverture

J'ai traité les **142 tickers** de ton univers comme des points de départ et non comme des relations présumées. Un arc n'est retenu ci-dessous que lorsqu'une source réglementaire ou une publication officielle permet d'établir explicitement la relation, l'exposition ou la concentration. Les relations simplement plausibles économiquement ne sont pas transformées en faits.

Pour éviter le *look-ahead bias*, la séparation centrale est **information publiquement disponible au plus tard le 14 octobre 2025** versus information apparue après cette date. Lorsqu'une date de publication ou de réception/dépôt n'a pas pu être établie avec suffisamment de certitude à partir du document consulté, j'inscris **NaN**. De même, « client non nommé représentant 17 % du CA » reste un nœud client anonyme et ne doit surtout pas être attribué par déduction à Samsung, TSMC, Apple ou une autre société.

Dans les tableaux, la citation dans **Source officielle** est le lien cliquable vers l'URL réglementaire ou corporate correspondante. Les pourcentages conservent leur dénominateur : chiffre d'affaires consolidé, ventes d'un segment, profits d'une alliance, volumes, etc. Un `>10 %` n'est jamais converti en 10 %.

La recherche fait ressortir une asymétrie importante : les semi-conducteurs, la pharmacie et l'aéronautique publient beaucoup plus de relations explicitement exploitables que les banques, retailers ou utilities, où les contreparties sont fréquemment anonymisées. Cette absence de ligne vérifiée doit donc être codée **NaN / non observé**, jamais comme absence économique de relation.

| Groupe | Tickers pour lesquels au moins un fait exploitable a été retenu ici | Tickers sans fait suffisamment explicite retenu dans cette passe |
|---|---|---|
| Technologie | ADBE, AMAT, AMD, CRM, IBM, INTC, KLAC, LRCX, MSFT, MU, NVDA, ORCL, QCOM | AAPL, ADI, CSCO, HPQ, MCHP, MRVL, MSTR, TXN |
| Communication | CMCSA, DIS, GOOG, GOOGL, NFLX, T | VZ |
| Consommation cyclique | AMZN, MCD, NKE | BKNG, EBAY, F, GME, HD, LOW, MAR, ROST, SBUX, TJX, YUM |
| Consommation défensive | KO, WMT | CL, COST, GIS, HSY, KMB, MDLZ, MO, PEP, PG, TGT |
| Énergie | CVX, EOG, HAL, OXY, SLB, VLO, WMB | COP, XOM |
| Finance | BRK-B, CME | AXP, BAC, BLK, C, COF, GS, JPM, MCO, MS, PNC, SCHW, SPGI, STT, USB, WFC |
| Santé | BMY, PFE, REGN, VRTX | ABT, AMGN, BIIB, BSX, CI, CVS, DHR, ELV, GILD, HUM, ISRG, JNJ, LLY, MDT, MRK, SYK, TMO, UNH |
| Industrie | BA, GE, LMT, RTX | CAT, CSX, DE, EMR, ETN, FDX, GD, HON, MMM, NOC, NSC, PH, UNP, UPS, WM |
| Matériaux | LIN | APD, FCX, NEM, NUE, SHW, STLD |
| Immobilier | EQIX | AMT, DLR, O, PLD, PSA, SPG |
| Utilities | — | AEP, D, DUK, EXC, NEE, SO, SRE |

**Ce tableau est une mesure de couverture documentaire de cette recherche, pas une mesure économique.** Par exemple, `VZ` dans la troisième colonne signifie « aucune relation répondant à ton seuil de preuve n'a été retenue ici », et non « Verizon n'a pas de fournisseurs ou partenaires ».

## Identité, classes d'actions et événements de structure

Ces faits doivent être traités avant la construction du graphe. Sinon, GOOG/GOOGL ou BRK.A/BRK.B peuvent créer artificiellement plusieurs entreprises à partir d'une seule entité économique.

| Ticker(s) | Entité / fait juridique vérifié | Conséquence pour le graphe | Date économique | Pub./dépôt | Réception | Statut | Source officielle |
|---|---|---|---|---|---|---|---|
| GOOG, GOOGL | **Alphabet Inc.**, CIK **1652044**. Alphabet est devenu le successeur émetteur de Google Inc. le 2 octobre 2015. Le Class A est coté sous **GOOGL** depuis le 3 avril 2014 ; le Class C sous **GOOG** depuis le 3 avril 2014 ; le Class B n'est pas coté. | Créer **un seul nœud entreprise `Alphabet Inc.`**, puis des nœuds/instruments `GOOGL/Class A` et `GOOG/Class C`. Les revenus et relations opérationnelles ne doivent jamais être comptés deux fois. | 2014-04-03 / 2015-10-02 | dépôt historique SEC | NaN | Actif | SEC Alphabet 10-K. citeturn19search8turn19search12turn19search28 |
| GOOG, GOOGL | Au 10-K FY2024, Alphabet continue d'avoir des actions Class A, B et C ; le document mentionne notamment 5,497 millions de Class C en circulation. | Confirme que GOOG/GOOGL restent des instruments différents du même émetteur au cutoff. | FY2024 | 2025 | NaN | Actif | Alphabet 2024 Form 10-K. citeturn19search4 |
| BRK-B | **Berkshire Hathaway Inc.**, CIK **1067983**, possède des actions Class A et Class B ; BRK.B représente la classe B, pas une deuxième entreprise. | Un seul nœud `Berkshire Hathaway Inc.` ; `BRK-B` = instrument/action. | permanent | 2025 pour le 10-K FY2024 | NaN | Actif | Berkshire Hathaway 2024 Form 10-K. citeturn13search4 |
| GE | Le 2 avril 2024, **General Electric Company** a finalisé la séparation de GE Vernova ; General Electric Company opère ensuite comme **GE Aerospace**. | Rupture structurelle majeure : ne pas faire comme si le GE pré-2024 et GE Aerospace post-spin avaient le même périmètre opérationnel. Créer `GE Vernova` comme nœud externe/spin-off avec date d'effet. | **2024-04-02** | 2024-04-01/02 | NaN | Terminé pour le spin-off ; GE Aerospace actif | SEC 8-K de General Electric. citeturn19search2turn19search18 |
| GE | Les résultats historiques et actifs/passifs de GE Vernova séparés sont ensuite présentés comme activités abandonnées dans les comptes de GE. | Important pour tes features fondamentales historiques : changement de périmètre, pas simple changement de secteur. | à partir de 2024-04-02 | 2024 | NaN | Actif | GE Form 10-Q. citeturn19search38 |
| WMT | La société était dénommée **Wal-Mart Stores, Inc.** avant le 1er février 2018 et **Walmart Inc.** à partir du 1er février 2018. | Alias historique à conserver pour entity resolution des anciens documents. | **2018-02-01** | SEC 2019 10-K | NaN | Terminé / nom actuel Walmart Inc. | Walmart Form 10-K. citeturn20search2 |

Pour `MSTR`, je n'ai pas retenu dans le tableau d'identité une date juridique de changement de raison sociale parce que les résultats accessibles dans cette passe donnaient des indications de *rebranding* mais pas une preuve SEC historique suffisamment propre pour satisfaire ton standard. **Il vaut mieux NaN qu'une date de changement juridique reconstruite à partir d'un changement marketing.**

## Technologie et communication — arcs et concentrations vérifiés

C'est la zone la plus riche de ton univers en données de graphe directement exploitables.

| Source → contrepartie | Type d'arc | Fait / produit / périmètre | Poids économique publié | Période économique | Début / fin | Statut au cutoff | Pub./réception | Source officielle |
|---|---|---|---|---|---|---|---|---|
| **AMD → TSMC** | fournisseur/foundry | AMD indique dépendre de TSMC pour **tous ses wafers microprocesseurs et GPU aux nœuds 7 nm ou plus avancés**. | `all` dans ce périmètre technologique ; pas un % du CA | FY2024 | début NaN / fin NaN | Actif | dépôt 2025 / réception NaN | AMD 2024 10-K. citeturn6view3 |
| **AMD → GlobalFoundries** | fournisseur/foundry | AMD indique utiliser principalement GlobalFoundries pour ses wafers sur les nœuds **supérieurs à 7 nm**. | NaN | FY2024 | NaN / NaN | Actif | 2025 / NaN | AMD 2024 10-K. citeturn6view3 |
| **AMD → TSMC / UMC / Samsung** | fournisseur/foundry | Fabrication des circuits intégrés de logique programmable auprès de ces fonderies. | NaN individuel | FY2024 | NaN / NaN | Actif | 2025 / NaN | AMD 2024 10-K. citeturn6view3 |
| **QCOM → Apple** | fournisseur/licence → client | Apple représente au moins 10 % des revenus consolidés Qualcomm FY2024. | **≥10 % du CA consolidé** | FY2024 | NaN / NaN | Actif | 2024 / NaN | Qualcomm FY2024 10-K. citeturn1search1 |
| **QCOM → Samsung** | fournisseur/licence → client | Samsung représente au moins 10 % des revenus consolidés Qualcomm FY2024. | **≥10 % du CA consolidé** | FY2024 | NaN / NaN | Actif | 2024 / NaN | Qualcomm FY2024 10-K. citeturn1search1 |
| **QCOM → Xiaomi** | fournisseur/licence → client externe | Xiaomi représente au moins 10 % des revenus consolidés Qualcomm FY2024. | **≥10 % du CA consolidé** | FY2024 | NaN / NaN | Actif | 2024 / NaN | Qualcomm FY2024 10-K. citeturn1search1 |
| **GlobalFoundries → QCOM** | foundry → client | Qualcomm identifie GlobalFoundries parmi ses principales fonderies. | NaN | FY2022 | NaN / NaN | Publié historiquement | 2022 / NaN | Qualcomm 2022 10-K. citeturn1search33 |
| **Samsung → QCOM** | foundry → client | Qualcomm identifie Samsung Electronics parmi ses principales fonderies. | NaN | FY2022 | NaN / NaN | Publié historiquement | 2022 / NaN | Qualcomm 2022 10-K. citeturn1search33 |
| **SMIC → QCOM** | foundry → client | SMIC est explicitement cité parmi les principales fonderies. | NaN | FY2022 | NaN / NaN | Publié historiquement | 2022 / NaN | Qualcomm 2022 10-K. citeturn1search33 |
| **TSMC → QCOM** | foundry → client | TSMC est explicitement cité parmi les principales fonderies. | NaN | FY2022 | NaN / NaN | Publié historiquement | 2022 / NaN | Qualcomm 2022 10-K. citeturn1search33 |
| **ASE / Amkor / Siliconware / STATSChipPAC → QCOM** | assemblage/test → client | Qualcomm les nomme comme principaux fournisseurs d'assemblage et de test. | NaN individuel | FY2022 | NaN / NaN | Publié historiquement | 2022 / NaN | Qualcomm 2022 10-K. citeturn1search33 |
| **AMAT → Samsung** | équipementier → client | Samsung représentait **12 %** du chiffre d'affaires net d'Applied Materials FY2024. | **12 % du net revenue AMAT** | FY2024 | exercice | Actif | 2024 / NaN | Applied Materials FY2024 10-K. citeturn7view0 |
| **AMAT → TSMC** | équipementier → client externe | TSMC représentait **11 %** du chiffre d'affaires net FY2024. | **11 % du net revenue AMAT** | FY2024 | exercice | Actif | 2024 / NaN | Applied Materials FY2024 10-K. citeturn7view0 |
| **AMAT → Intel** | équipementier → client | Historique : Intel représentait **10 %** du CA net AMAT en FY2022 ; TSMC 20 % et Samsung 12 % cette année-là. | 10 % pour Intel FY2022 | FY2022 | exercice | Historique, ne pas forward-fill sans preuve | 2024 disclosure / NaN | Applied Materials FY2024 10-K comparatifs. citeturn7view0 |
| **AMAT → foundry/logic** | exposition industrie cliente | En FY2024, le segment Semiconductor Systems représentait 73 % des revenus ; dans ses ventes de systèmes semi, la ventilation indiquée était **68 % foundry/logic, 28 % DRAM, 4 % Flash**. | 73 % du CA pour le segment ; ventilation interne 68/28/4 | FY2024 | exercice | Actif | 2024 / NaN | Applied Materials 10-K. citeturn7view1 |
| **KLAC → TSMC** | équipementier → client externe | TSMC représentait **plus de 10 %** du CA total de KLA en 2024, 2023 et 2022. | **>10 % du CA total** | FY2022–FY2024 | au moins ces 3 exercices | Actif FY2024 | 2024 / NaN | KLA FY2024 10-K. citeturn6view1 |
| **KLAC → Samsung** | équipementier → client | Samsung dépassait 10 % du CA KLA en 2023 et 2022 ; le document ne le place pas au-dessus du seuil en 2024. | >10 % FY22/FY23 ; FY24 = NaN sous forme exacte | FY2022–23 | fin économique du dépassement de seuil non connue | Historique | 2024 / NaN | KLA FY2024 10-K. citeturn6view1 |
| **LRCX → client non nommé A** | fournisseur → client anonyme | Un client représentait **17 %** des revenus FY2024. | **17 % du CA** | FY2024 | exercice | Actif/historique | 2025 / NaN | Lam Research FY2025 10-K, comparatif FY2024. citeturn7view3 |
| **MU → client non nommé A** | fournisseur → client anonyme | Un client représentait **10 %** du CA total Micron FY2024. | **10 % du CA** | FY2024 | exercice | Actif/historique | 2024 / NaN | Micron FY2024 10-K. citeturn0search2 |
| **MU → géographies hors États-Unis** | exposition géographique | Près de la moitié du CA FY2024 provenait de clients dont le siège se trouve hors États-Unis ; plus de 80 % des produits étaient expédiés hors États-Unis. | ≈ moitié du CA ; **>80 % des expéditions** | FY2024 | exercice | Actif | 2024 / NaN | Micron FY2024 10-K. citeturn0search9 |
| **NVDA → client direct non nommé A** | fournisseur → client anonyme | NVIDIA publie qu'un client direct représentait **13 %** de ses revenus FY2024. | **13 % du CA** | FY2024 NVIDIA | exercice | Historique | 2025 / NaN | NVIDIA FY2025 10-K, comparatif FY2024. citeturn5search15 |
| **UCTT → AMAT** | fournisseur externe → client univers | Ultra Clean Holdings cite Applied Materials parmi ses deux plus gros clients, chacun représentant plus de 10 % du CA en 2024. | **>10 % du CA UCTT** | FY2024 | exercice | Actif | 2025 / NaN | UCTT 2024 10-K. citeturn5search20 |
| **UCTT → LRCX** | fournisseur externe → client univers | Même constat pour Lam Research. | **>10 % du CA UCTT** | FY2024 | exercice | Actif | 2025 / NaN | UCTT 2024 10-K. citeturn5search20 |
| **INTC ↔ UMC** | R&D / fabrication / foundry | Intel et UMC ont annoncé une collaboration pour développer une plateforme **12 nm**, produite dans des fabs Intel aux États-Unis. | NaN | annoncé 2024 | début 2024 / fin NaN | Annoncé/développement | 2024 / NaN | Communication/filing Intel. citeturn0search14turn5search3 |
| **INTC ↔ TSMC / Samsung** | concurrence explicite | Intel identifie explicitement TSMC et Samsung parmi ses concurrents dans la fonderie. | N/A | FY2024 | NaN | Actif | 2025 / NaN | Intel 2024 10-K. citeturn5search3 |
| **ADBE ↔ MSFT** | partenariat technologique | Adobe et Microsoft ont annoncé l'intégration de workflows et d'insights Adobe Experience Cloud à Microsoft Copilot for Microsoft 365. | NaN | annoncé **2024-03-26** | 2024 / NaN | Annoncé/actif | **2024-03-26** / NaN | Adobe, communiqué officiel. citeturn4search1 |
| **CRM ↔ AWS/AMZN** | cloud / distribution / intégration | Extension du partenariat stratégique : certains produits Salesforce doivent être achetables via **AWS Marketplace**, avec davantage d'intégrations entre Salesforce et AWS. | NaN | annoncé **2023-11-27** | 2023 / NaN | Actif | **2023-11-27** / NaN | Salesforce communiqué officiel. citeturn4search2 |
| **CRM ↔ AWS/AMZN** | cloud / IA | Salesforce avait également annoncé les intégrations BYOL/BYO LLM entre AWS et Salesforce Data Cloud. | NaN | 2023 | 2023 / NaN | Actif | 2023-09 / NaN | Salesforce officiel. citeturn4search10 |
| **ORCL ↔ MSFT** | cloud infrastructure | **Oracle Database@Azure** fournit un accès aux services Oracle Database sur OCI déployés dans les datacenters Azure. | NaN | annoncé 2023-09-14 ; GA 2023-12-13 | **2023-12-13** pour GA / NaN | Actif | 2023-09-14 et 2023-12-13 | Oracle/Microsoft officiel. citeturn4search3turn4search15 |
| **ORCL ↔ GOOG/GOOGL** | cloud infrastructure | Oracle a annoncé un accord pour interconnecter OCI et Google Cloud et construire initialement **12 régions/datacenters OCI dans Google Cloud**. | 12 implantations initialement prévues | annoncé **2024-05-31** | 2024 / NaN | Annoncé/déploiement | **2024-05-31** / NaN | Oracle communication officielle. citeturn3search19 |
| **ORCL → AWS / Google Cloud / Azure** | distribution cloud | Le FY2025 10-K indique que les services Oracle Autonomous Database sont disponibles via AWS, Google Cloud et Microsoft Azure. | NaN | FY2025 | au cutoff / NaN | Actif | 2025 / NaN | Oracle FY2025 10-K. citeturn3search3 |
| **MSFT ↔ OpenAI** | investissement / partenariat IA | Microsoft décrit une coopération débutée en 2019 et a annoncé en janvier 2023 une troisième phase avec un investissement pluriannuel de plusieurs milliards de dollars. | « multibillion-dollar », montant exact non donné dans cette source | 2019 puis 2023 | 2019 / NaN | Actif au cutoff | **2023-01-23** / NaN | Microsoft officiel. citeturn4search24turn4search32 |
| **IBM ↔ AWS, MSFT, ORCL, CRM, ADBE, Samsung, SAP, Palo Alto** | partenaires technologiques | IBM cite explicitement ces entreprises parmi ses partenaires stratégiques. | NaN individuel | FY2024 | NaN / NaN | Actif à date source | 2025 / NaN | IBM 2024 10-K. citeturn3search16 |
| **DIS → CMCSA** | contenu → distributeur | Comcast a annoncé l'arrivée de **Disney+ et ESPN+** sur ses plateformes Xfinity. | NaN | annoncé 2020-12-10 | NaN / NaN | Relation de distribution publiée | **2020-12-10** / NaN | Comcast officiel. citeturn2search2 |
| **NFLX → CMCSA** | contenu → distributeur | Comcast cite Netflix parmi les services disponibles via X1/Flex. | NaN | publication 2020 | NaN / NaN | Actif à date source | 2020-12-10 / NaN | Comcast officiel. citeturn2search2 |
| **AMZN/Prime Video → CMCSA** | contenu → distributeur | Prime Video est également cité dans l'écosystème de distribution X1/Flex. | NaN | publication 2020 | NaN / NaN | Actif à date source | 2020-12-10 / NaN | Comcast officiel. citeturn2search2 |
| **T → Ericsson** | équipement réseau / Open RAN | AT&T a annoncé une collaboration Open RAN avec Ericsson ; ses dépenses pourraient approcher **14 Md$ sur cinq ans** et les premiers sites totalement intégrés avec Ericsson/Fujitsu devaient démarrer en 2024. | jusqu'à environ **14 Md$ / 5 ans**, périmètre du programme | 2024–~2028 selon annonce | 2024 / NaN | Annoncé/exécution | **2023-12-04** / NaN | AT&T officiel. citeturn2search3 |

### Comment transformer ce bloc en features

Plusieurs variables immédiatement exploitables apparaissent sans aucune inférence sectorielle :

`named_customer_share`, `anonymous_customer_share`, `supplier_named_count`, `foundry_dependency_flag`, `leading_edge_single_foundry_flag`, `cloud_partner_count`, `cross_cloud_database_flag`, `strategic_partner_degree`, `customer_concentration_gt10_count`, `foreign_shipments_share`, `supplier_graph_in_degree`, `supplier_graph_out_degree`.

Il faut surtout **ne pas remplacer les clients anonymes par une estimation nominale**. Par exemple, le 17 % publié par Lam Research est une information de concentration parfaitement exploitable même sans nom : `largest_customer_share = 0.17` et `largest_customer_identity = NaN`. citeturn7view3

## Consommation, santé et industrie — chaînes de valeur et partenariats

| Source → contrepartie | Type d'arc | Fait / périmètre | Poids économique publié | Période | Début / fin | Statut au cutoff | Pub./réception | Source officielle |
|---|---|---|---|---|---|---|---|---|
| **NKE → fabricants contractuels non nommés** | production externalisée | En FY2024, quatre fabricants contractuels de chaussures représentaient chacun plus de 10 % de la production et ensemble **57 %** de la production de chaussures Nike. | **57 % de la production chaussures** pour les 4 | FY2024 | exercice | Actif | 2024 / NaN | Nike FY2024 10-K. citeturn8search8 |
| **NKE → Vietnam** | exposition production pays | 50 % des chaussures Nike FY2024 étaient fabriquées au Vietnam. | **50 % des chaussures** | FY2024 | exercice | Actif | 2024 / NaN | Nike FY2024 10-K. citeturn8search8 |
| **NKE → Indonésie** | exposition production pays | 27 % des chaussures étaient fabriquées en Indonésie. | **27 %** | FY2024 | exercice | Actif | 2024 / NaN | Nike FY2024 10-K. citeturn8search8 |
| **NKE → Chine** | exposition production pays | 18 % des chaussures étaient fabriquées en Chine. | **18 %** | FY2024 | exercice | Actif | 2024 / NaN | Nike FY2024 10-K. citeturn8search8 |
| **MCD → franchisés** | franchise | Environ **95 % des restaurants McDonald's** étaient franchisés à fin 2024. | ≈**95 % du nombre de restaurants** | 2024-12-31 | NaN / NaN | Actif | 2025 / NaN | McDonald's 2024 10-K. citeturn8search1 |
| **MCD ← franchisés conventionnels** | royalties/rents | McDonald's perçoit des loyers et royalties généralement fondés sur un pourcentage des ventes des restaurants conventionnellement franchisés, plus des frais initiaux. | taux individuel NaN | FY2024 | NaN / NaN | Actif | 2025 / NaN | McDonald's 10-K. citeturn8search21 |
| **KO → partenaires embouteilleurs** | concentré/sirop → embouteilleur | Coca-Cola vend concentrés et sirops à des embouteilleurs consolidés et non consolidés ; le timing de reconnaissance dépend de la structure de propriété de l'embouteilleur. | NaN | FY2023/24 | NaN / NaN | Actif | 2024 / NaN | Coca-Cola 2023 10-K. citeturn20search8 |
| **KO → système Coca-Cola mondial** | volume | Le système a vendu **33,7 milliards de caisses-unités** de produits en 2024. | **33,7 Md unit cases** | FY2024 | exercice | Actif | 2025 / NaN | Coca-Cola 2024 10-K. citeturn20search0 |
| **KO → boissons gazeuses** | exposition produit | Les sparkling soft drinks représentaient **69 % du volume mondial en caisses-unités** en 2024 ; Trademark Coca-Cola en représentait 47 %. | 69 % et 47 %, dénominateur = volume mondial | FY2024 | exercice | Actif | 2025 / NaN | Coca-Cola 2024 10-K. citeturn20search0 |
| **WMT ← fournisseurs → réseau distribution international** | supply chain | La majorité des achats Walmart International FY2025 transitait par **184 installations de distribution** ; le solde était expédié directement par les fournisseurs. | « majorité », pas de % | FY2025 | exercice | Actif | 2025 / NaN | Walmart FY2025 10-K. citeturn20search3 |
| **BMY ↔ PFE** | co-développement / commercialisation | Bristol Myers Squibb et Pfizer développent et commercialisent conjointement **Eliquis** ; BMS indique que les profits/pertes sont partagés à égalité mondialement, avec exceptions dans certains pays. | **50/50 des profits/pertes** dans le périmètre principal | FY2024 | NaN / NaN | Actif | 2025 / NaN | Bristol Myers Squibb 2024 10-K. citeturn10view0 |
| **BMY ← PFE / alliance Eliquis** | financement R&D | Pfizer finance **50 % à 60 %** des coûts de développement selon l'étude. | **50–60 % des coûts concernés** | FY2024 | NaN / NaN | Actif | 2025 / NaN | BMS 2024 10-K. citeturn10view0 |
| **BMY ↔ PFE / Eliquis** | poids économique | BMS publie **13,333 Md$ de revenus d'alliance Eliquis** en 2024 et **6,419 Md$ de paiements à Pfizer** au titre du partage des profits. | 13,333 Md$ ; 6,419 Md$ | FY2024 | exercice | Actif | 2025 / NaN | BMS 2024 10-K. citeturn10view0 |
| **PFE ↔ BioNTech** | co-développement/commercialisation | Pour **Comirnaty**, Pfizer et BioNTech partagent à égalité les coûts de développement et le profit brut de commercialisation dans le périmètre contractuel. | **50/50** | FY2024 | NaN / NaN | Actif | 2025 / NaN | Pfizer 2024 10-K. citeturn9search5 |
| **REGN ↔ Sanofi** | collaboration pharma | Regeneron indique que les revenus de collaboration Sanofi, principalement sa part des profits Dupixent, représentaient **32 % de ses revenus totaux 2024**. | **32 % du CA REGN** | FY2024 | exercice | Actif | 2025 / NaN | Regeneron 2024 10-K. citeturn9search2 |
| **Sanofi → REGN / Dupixent** | commercialisation / partage de profit | Sanofi enregistre les ventes mondiales de Dupixent dans le cadre de la collaboration, Regeneron recevant sa part économique selon l'accord. | voir 32 % du CA REGN ci-dessus | FY2024 | NaN / NaN | Actif | 2025 / NaN | Regeneron 10-K. citeturn9search2turn9search25 |
| **VRTX ↔ CRISPR Therapeutics** | co-développement / Casgevy | Depuis le 1er juillet 2021, les profits et pertes nets relatifs à **Casgevy** sont répartis **60 % Vertex / 40 % CRISPR Therapeutics**. | **60/40** | depuis 2021-07-01 | 2021-07-01 / NaN | Actif | 2025 / NaN | Vertex 2024 10-K. citeturn10view3 |
| **CRISPR Therapeutics → VRTX** | remboursement R&D | CRISPR rembourse 40 % de certains coûts de R&D conformément à l'accord Casgevy. | **40 % des coûts couverts** | depuis accord | NaN / NaN | Actif | 2025 / NaN | Vertex 2024 10-K. citeturn10view3 |
| **Editas → VRTX** | licence IP | En décembre 2023, Vertex a obtenu d'Editas une sous-licence non exclusive CRISPR/Cas9 couvrant notamment SCD/TDT et Casgevy. | **50 M$ upfront** ; jusqu'à 50 M$ additionnels + milestones/royalties | depuis 2023-12 | 2023-12 / NaN | Actif | 2025 / NaN | Vertex 2024 10-K. citeturn10view3 |
| **VRTX ↔ Orna Therapeutics** | collaboration / licence R&D | Accord stratégique annoncé en décembre 2024 ; Vertex verse 40 M$ upfront et investit 25 M$ via note convertible. | **40 M$ upfront + 25 M$ note** ; jusqu'à 635 M$ de milestones SCD/TDT et jusqu'à 365 M$ par indication additionnelle | depuis 2024-12 | 2024-12 / NaN | Actif | 2025 / NaN | Vertex 2024 10-K. citeturn10view3 |
| **BMY ↔ SystImmune** | co-développement/licence | Collaboration autour de **BL-B01D1** ; développement/commercialisation conjoints aux États-Unis avec partage économique, responsabilités régionales ailleurs. | **800 M$ upfront**, jusqu'à **7,6 Md$** de milestones potentiels | depuis accord | NaN / NaN | Actif | 2025 / NaN | BMS 2024 10-K. citeturn10view0 |
| **RTX/Collins → BA + Airbus** | équipementier aéronautique → OEM | Boeing et Airbus réunis représentaient **16 % des ventes du segment Collins Aerospace** en 2024. | **16 % des ventes Collins, combiné** | FY2024 | exercice | Actif | 2025 / NaN | RTX 2024 10-K. citeturn11search2 |
| **LMT → programme F-35** | programme / donneur d'ordre public | Le programme F-35 représentait **26 % des ventes nettes consolidées Lockheed Martin** et 65 % des ventes du segment Aeronautics en 2024. | **26 % consolidated net sales ; 65 % Aeronautics** | FY2024 | exercice | Actif | 2025 / NaN | Lockheed Martin 2024 10-K. citeturn11search10 |
| **Spirit AeroSystems → BA** | fournisseur exclusif | Pour le 787, Spirit était contractuellement fournisseur exclusif du fuselage avant et de certains éléments de bord d'attaque de voilure. | NaN | relation historique | NaN / jusqu'au changement structurel | Actif historiquement | 2019 / NaN | Spirit AeroSystems 10-K. citeturn12search8 |
| **GE Aerospace → BA** | moteurs → OEM | Le Boeing 787 propose notamment le moteur **GEnx-1B de GE Aerospace** comme motorisation. | NaN | programme 787 | NaN / NaN | Actif | NaN / NaN | Boeing, page programme 787. citeturn12search2 |
| **BA ↔ Spirit AeroSystems** | acquisition annoncée | Boeing a signé le 1er juillet 2024 un accord définitif pour acquérir Spirit AeroSystems. | valeur des fonds propres annoncée ≈ **4,7 Md$** ; valeur transactionnelle ≈ **8,3 Md$** | annonce 2024-07-01 | 2024-07-01 / voir évolution post-cutoff | **Annoncé, non encore finalisé au cutoff** | **2024-07-01** / NaN | Boeing officiel. citeturn12search1 |
| **BA → Spirit AeroSystems** | financement / soutien fournisseur | Boeing indique avoir accepté en 2023–2024 de fournir à Spirit jusqu'à **1,067 Md$** pour liquidité, montée en cadence, tooling 787 et capex. | jusqu'à **1,067 Md$** | 2023–2024 | 2023 / NaN | Actif à date du 10-K | 2025 / NaN | Boeing 2024 10-K. citeturn12search4 |

Le sous-graphe santé est particulièrement intéressant pour des features car les publications donnent non seulement l'existence de l'arc mais souvent **son partage économique**. Un arc `VRTX ↔ CRISPR` à 60/40 ou `BMY ↔ PFE` à 50/50 contient bien davantage d'information qu'un simple booléen `partnership = 1`. citeturn10view3turn10view0

## Énergie, matériaux, finance et immobilier — expositions vérifiables

Dans ces secteurs, beaucoup de relations existent mais les 10-K publient davantage des concentrations ou catégories que des listes complètes de contreparties. Cela reste très utile pour des features d'exposition.

| Source → contrepartie/exposition | Type | Fait vérifié | Poids / unité | Période | Statut au cutoff | Pub./réception | Source officielle |
|---|---|---|---|---|---|---|---|
| **WMB → 10 principaux clients pipelines** | concentration clients | Les dix principaux clients des pipelines inter-États de Williams représentaient environ **45 %** des revenus correspondants en 2024. | **≈45 % des revenus des pipelines inter-États** | FY2024 | Actif | 2025 / NaN | Williams 2024 10-K. citeturn14search1 |
| **WMB → Transco** | filiale / infrastructure | Transco est l'une des principales activités de pipeline de Williams ; le système comptait environ **9 700 miles** dans la publication FY2023. | longueur ≈9 700 miles | FY2023 | Actif | 2024 / NaN | Williams 2023 10-K. citeturn14search29 |
| **VLO ← fournisseurs mondiaux** | approvisionnement | Valero achète dans le monde ses feedstocks pétroliers et bas-carbone ainsi que catalyseurs, produits chimiques, matériaux de traitement et consommables métalliques. | NaN | FY2024 | Actif | 2025 / NaN | Valero 2024 10-K. citeturn14search2 |
| **VLO ← pétrole brut / feedstocks** | exposition matière | La marge du raffinage dépend notamment du prix des carburants vendus et du coût du brut et autres feedstocks traités. | NaN | FY2024 | Actif | 2024 / NaN | Valero 2024 10-Q. citeturn14search38 |
| **DistributionNOW/DTI → HAL, SLB** | fournisseur externe → oilfield services | DTI cite Halliburton et SLB parmi ses clients de services pétroliers ; cette catégorie de clients représentait environ **46 % de son CA 2024**. | catégorie OSC = **≈46 % du CA DTI**, pas pourcentage individuel | FY2024 | Actif | 2025 / NaN | DTI 2024 10-K. citeturn14search7 |
| **DTI → CVX, EOG, OXY** | fournisseur externe → E&P | Chevron, EOG et Occidental sont explicitement cités parmi les clients E&P de DTI ; la catégorie E&P représentait environ **48 % du CA 2024**. | catégorie E&P = **≈48 % du CA DTI**, pas individuel | FY2024 | Actif | 2025 / NaN | DTI 2024 10-K. citeturn14search7 |
| **LIN → clients industriels diversifiés** | industries clientes | Linde cite santé, chimie/énergie, manufacturing, métaux/mines, alimentaire/boissons et électronique comme principaux marchés servis. | 89 % des ventes 2024 provenaient des trois segments géographiques industriels Americas/EMEA/APAC ; 11 % principalement Engineering/Other | FY2024 | Actif | 2025 / NaN | Linde 2024 10-K. citeturn15search0 |
| **LIN ← électricité/gaz naturel/feedstocks** | exposition intrants | Les contrats long terme de Linde permettent généralement de répercuter des variations de coûts d'énergie et de feedstock, notamment électricité et gaz naturel. | taux NaN | FY2024 | Actif | 2025 / NaN | Linde 2024 10-K. citeturn15search0 |
| **LIN → clients on-site** | contrats d'approvisionnement long terme | Les contrats on-site exigent généralement que le client s'approvisionne auprès de Linde et comportent des obligations minimales d'achat. Au 30 septembre 2024, la considération estimée liée aux minimums futurs et ventes d'usines était d'environ **59 Md$**. | **≈59 Md$** de considération future estimée, pas du CA courant | 2024-09-30 | Actif | 2024 / NaN | Linde 10-Q Q3 2024. citeturn15search28 |
| **BRK → Berkshire Hathaway Energy** | participation | Berkshire détenait **92 %** de Berkshire Hathaway Energy à fin 2023 selon son 10-K. | **92 % du capital** | 2023-12-31 | Actif à date source | 2024 / NaN | Berkshire Hathaway 2023 10-K. citeturn13search8 |
| **BRK → GEICO** | filiale | GEICO fait partie des activités d'assurance underwriting de Berkshire. | contrôle consolidé ; % NaN dans l'extrait | FY2024 | Actif | 2025 / NaN | Berkshire Hathaway 2024 10-K. citeturn13search4 |
| **CME ↔ FICC** | infrastructure de marché / cross-margining | CME décrit un dispositif de cross-margining avec **Fixed Income Clearing Corporation** ; une amélioration entrée en vigueur en janvier 2024 permet des gains de capital pour certains membres compensateurs exposés aux Treasuries et futures de taux CME. | NaN | depuis **2024-01** | Actif | 2024 / NaN | CME 2023 10-K. citeturn13search37 |
| **CME ↔ OCC** | infrastructure de marché / cross-margining | CME nomme aussi **Options Clearing Corporation** comme autre chambre avec laquelle un cross-margining est possible. | NaN | FY2023/24 | Actif | 2024 / NaN | CME 2023 10-K. citeturn13search37 |
| **EQIX → clients** | concentration locataires/clients | Equinix comptait **plus de 10 000 clients** à fin 2024 et aucun client ne représentait 10 % ou plus des revenus business totaux. | largest customer **<10 %** du total business revenue | 2024-12-31/FY2024 | Actif | 2025 / NaN | Equinix 2024 10-K. citeturn17search3 |
| **EQIX ← électricité** | dépendance énergétique | Equinix publiait déjà que ses achats d'énergie renouvelable couvraient la consommation électrique de sites, y compris charge clients et overhead, ce qui confirme que la fourniture électrique est un input direct du modèle de datacenter. | NaN | FY2021 | fait historique, ne pas forward-fill quantitativement | 2022 / NaN | Equinix 2021 10-K. citeturn17search12 |

Sur les **utilities**, je n'ai pas transformé les résultats génériques de mix énergétique ou de réglementation en arcs nommés lorsqu'ils n'apportaient ni contrepartie explicite ni contrat identifiable. Pour AEP, D, DUK, EXC, NEE, SO et SRE dans cette extraction, les champs de relations nommées doivent donc rester **NaN**, et non `0`.

Même logique pour les banques : un établissement utilise évidemment Visa, Mastercard, correspondants, clearing houses et infrastructures diverses, mais cela ne suffit pas à créer une relation historique datée sans preuve explicite correspondant au périmètre recherché.

## Évolutions postérieures au cutoff et prévention du look-ahead

La frontière du **14 octobre 2025** est importante. Les faits suivants sont utiles pour ton année pilote, mais ils ne doivent pas apparaître dans une feature calculée à une date antérieure à leur publication.

| Entité / arc | Évolution post-cutoff | Date connue | Conséquence pour la base | Source officielle |
|---|---|---|---|---|
| **BA ↔ Spirit AeroSystems** | L'acquisition que Boeing avait annoncée le 1er juillet 2024 a finalement été **achevée le 8 décembre 2025**. | **2025-12-08** | L'arc `acquisition_announced` devient `acquisition_completed`; à partir de cette date, Spirit ne doit plus être traité de la même manière comme fournisseur tiers indépendant. | Boeing, publication officielle de clôture. citeturn12search13turn12search1 |
| **LIN → clients on-site / backlog contractuel** | Au 30 septembre 2025, la considération future estimée liée aux minimums d'achat et ventes d'usines atteignait environ **62 Md$**, contre ~59 Md$ au 30 septembre 2024. | période **2025-09-30**, publication après la période | La valeur 62 Md$ est une observation nouvelle ; ne pas la réinjecter dans un snapshot 2024 ou pré-publication. | Linde 2025 10-Q. citeturn15search8turn15search28 |
| **T ↔ T-Mobile ↔ VZ** | AT&T, T-Mobile et Verizon ont annoncé/lancé une **joint venture** visant l'extension de couverture dans des zones mal desservies aux États-Unis. | **2026-09-29** | Créer trois arcs de JV seulement à compter de l'annonce 2026, jamais dans le graphe historique 2025. | AT&T Investor Relations / newsroom officiel. citeturn17search10turn17search28 |

Cette temporalisation change substantiellement le graphe. Par exemple, pour Boeing–Spirit, une représentation correcte est conceptuellement :

| Intervalle | BA → Spirit | Spirit → BA | Nature économique |
|---|---:|---:|---|
| avant 2024-07-01 | 0/NaN acquisition | 1 si relation fournisseur étayée | fournisseur/OEM |
| 2024-07-01 → 2025-12-07 | `acquisition_announced = 1` | fournisseur toujours distinct | fournisseur + cible annoncée |
| à partir de 2025-12-08 | `acquisition_completed = 1` | à reclassifier selon périmètre consolidé | relation intra-groupe/acquise |

La valeur `0` ci-dessus ne convient que pour **l'état d'un événement explicitement défini** tel que `acquisition_announced`; elle ne doit pas être utilisée pour dire « aucune relation économique » en l'absence de preuve. L'annonce du 1er juillet 2024 et la clôture du 8 décembre 2025 sont toutes deux officiellement documentées. citeturn12search1turn12search13

## Structure recommandée pour tes features et champs encore NaN

À partir de ces résultats, je séparerais radicalement la **table des faits bruts** de la **table des features**. Une erreur fréquente serait d'encoder directement `AMD_TSMC = 1`; tu perdrais alors la technologie, la période, le sens et le niveau de dépendance pourtant explicitement publiés par AMD. citeturn6view3

La granularité minimale d'un fait peut être :

| Champ | Exemple |
|---|---|
| `subject_entity` | Advanced Micro Devices, Inc. |
| `subject_ticker` | AMD |
| `object_entity` | Taiwan Semiconductor Manufacturing Co. |
| `object_ticker_in_universe` | NaN |
| `relationship_type` | foundry_supplier |
| `direction` | TSMC → AMD |
| `product_scope` | microprocessor_and_GPU_wafers_7nm_or_smaller |
| `economic_value` | NaN |
| `economic_unit` | NaN |
| `denominator` | NaN |
| `qualitative_weight` | all_wafers_in_scope |
| `economic_start_date` | NaN |
| `economic_end_date` | NaN |
| `observation_period` | FY2024 |
| `announcement_date` | NaN |
| `publication_date` | date du 10-K si établie |
| `receipt_date` | NaN si non établie |
| `status` | active_as_of_source |
| `source_type` | SEC_10-K |
| `source_document` | AMD 2024 Form 10-K |
| `source_url` | citation officielle SEC correspondante citeturn6view3 |
| `evidence_strength` | direct_explicit |
| `counterparty_named` | 1 |
| `available_at_feature_date` | fonction de la date du dépôt |

Pour les concentrations anonymes, le modèle devrait accepter un nœud synthétique du type `ANON_CUSTOMER_LRCX_2024_01`. Lam Research publie une concentration de 17 % pour un client FY2024 sans fournir son identité ; cette donnée est informative et ne justifie aucune tentative d'identification probabiliste dans la table de vérité. citeturn7view3

Une architecture de features robuste peut ensuite calculer, à chaque date \(t\), des agrégats du type :

| Famille de feature | Construction sans fuite temporelle |
|---|---|
| `largest_named_customer_share_t` | dernier pourcentage explicitement disponible avant \(t\), avec expiration/decay plutôt qu'un forward-fill perpétuel |
| `largest_anonymous_customer_share_t` | idem, mais identité conservée NaN |
| `customer_gt10_count_t` | nombre de clients déclarés ≥ ou >10 %, en conservant exactement l'opérateur publié |
| `named_supplier_count_t` | fournisseurs explicitement nommés et actifs au dernier état documentaire |
| `single_source_technology_flag_t` | 1 seulement lorsqu'un document donne une dépendance explicite, comme AMD/TSMC sur le périmètre ≤7 nm citeturn6view3 |
| `partnership_degree_t` | nombre de partenariats officiellement annoncés et non terminés |
| `joint_economic_share_t` | part de profit/coût publiée, par exemple 60/40 Vertex–CRISPR ou 50/50 BMS–Pfizer citeturn10view3turn10view0 |
| `contracted_backlog_t` | obligations/minimums futurs publiés avec unité et date d'observation, comme Linde 59 Md$ au 30/09/2024 citeturn15search28 |
| `production_country_hhi_t` | calculé uniquement à partir des parts pays réellement publiées, par exemple Nike 50 % Vietnam, 27 % Indonésie, 18 % Chine en FY2024 citeturn8search8 |
| `graph_supplier_indegree_t` | nombre de fournisseurs identifiés par preuves disponibles avant \(t\) |
| `graph_customer_outdegree_t` | nombre de clients explicitement identifiés |
| `external_counterparty_ratio_t` | proportion des voisins du graphe hors univers des 142 |
| `relationship_age_days_t` | \(t-\) date de début uniquement si date de début publiée ; sinon NaN |
| `event_status_t` | announced / active / completed / terminated, jamais reconstruit rétroactivement |
| `source_staleness_days_t` | âge de la dernière preuve documentaire disponible au jour \(t\) |

La règle la plus importante est de **séparer “pas observé” et “observé comme absent”**. Dans ce dataset, la plupart des trous sont du premier type. Ainsi, pour `AAPL → fournisseur X`, `VZ → équipementier X`, `JPM → réseau X` ou `NEE → fournisseur X`, l'absence de relation dans les tableaux ci-dessus doit devenir `NaN`. De la même manière, le fait que KLA cite Samsung au-dessus de 10 % en 2022–2023 mais pas en 2024 ne permet pas de coder `customer_relationship = 0` en 2024 ; seule la variable **`customer_share_gt10`** peut passer de vrai à non confirmé/false selon la définition précise du disclosure. citeturn6view1

Enfin, plusieurs arcs trouvés montrent pourquoi les **nœuds externes sont indispensables**. TSMC, GlobalFoundries, Samsung, UMC, SMIC, ASE, Amkor, BioNTech, Sanofi, CRISPR Therapeutics, Editas, Orna, SystImmune, Spirit AeroSystems, Airbus, Ericsson, FICC et OCC apportent une grande partie de la structure économique observable de ton univers, même lorsqu'ils ne font pas partie de tes 142 tickers. Les supprimer réduirait fortement l'information de réseau effectivement publiée par AMD, Qualcomm, BMS, Pfizer, Regeneron, Vertex, RTX, Boeing et CME. citeturn6view3turn1search33turn10view0turn9search5turn9search2turn10view3turn11search2turn12search8turn13search37