# GNN US : inventaire des preuves encore à récupérer

## Extension des contreparties cotées

L'[inventaire international et la production PFE](../../../src/pfe/graph/us-counterparty-features.md)
ajoutent 87 séries hourly sur l'année pilote, sans modifier les 142 actifs
tradés ni la v6. Holding/filiale et ordinaire/ADR restent distincts ; sociétés
sans série propre gardées dans le graphe avec masques. La couverture juridique
et historique demeure partielle, pas rendue complète par ces nouveaux prix.

## Mise à jour : features v6

La [troisième recherche par ticker](../../../src/pfe/graph/us-economic-gnn-research-v6.md)
ajoute 29 sources officielles, 51 assertions et 19 mesures. Les neuf anciens
trous de réseau nommé sont documentés : **142 / 142** actions ont désormais
un réseau nommé au moins une fois et en fin de replay. Les NaN sur les 56
colonnes passent de **24,26 % à 19,02 %**, sans perte d'observation ni
transition valeur → NaN. Ce replay reste exploratoire, non-PIT et incomplet.

Priorités actuelles :

- **Continuité temporelle** avant d'accumuler des liens statiques. Les fractions
  de barres avec réseau nommé restent faibles pour **VLO 19,05 %, MU 20,15 %,
  MMM 40,46 %, KMB 41,24 % et CVS 60,41 %**. Chercher les publications datées
  antérieures et les confirmations propres à chaque relation.
- Parmi les neuf anciens trous, **COF reste à 65,42 %** des barres et
  **SPG à 90,51 %**. Le réseau des sept autres est observé sur toute leur
  grille, mais cela ne les rend pas économiquement exhaustifs.
- **Poids propres et dénominateurs** : les parts clients constituent environ
  74 % des NaN restants. Une partie est structurelle entre canaux alternatifs.
  Ni poids uniformes, ni part d'un groupe affectée à une entreprise, ni zéro
  pour un contrat confidentiel. Intuitive/Fosun reste majoritaire sans
  pourcentage exact publié dans la preuve retenue.
- **Fin, périmètre et identité** : échéances, ruptures, cessions et changements
  d'actionnaire ; historique certifié des classifications pour les 142,
  archives primaires complètes et 38 lignes héritées toujours en attente.
- **Avant benchmark** : consulter `economic-gnn-20251014-20261014-v6/audit/`
  par ticker/feature. Sélection TRAIN uniquement, types de liens distincts,
  masques conservés et opt-in explicite au replay non-PIT.

## État v5 archivé

La [continuation par ticker](../../../src/pfe/graph/us-economic-gnn-research.md) ajoute
36 sources officielles, 63 assertions et 20 mesures sans modifier les
preuves héritées. Les 17 tickers auparavant muets sur toute l'année ont
désormais une observation admissible. En fin de replay : **142 / 142
observés**, **133 / 142 avec réseau nommé**. Ce n'est toujours pas une
couverture économique complète ni un historique certifié PIT.

Priorités actuelles :

- Réseau économique nommé pour **ABT, APD, COF, GIS, ISRG, NKE, PSA, SPG,
  UNH** ; ne pas transformer une exposition, une fusion ou un partenariat
  social en contrat commercial pour atteindre artificiellement 142.
- Début et continuité du pilote pour les tickers nouvellement observés :
  une preuve publiée en 2026 ne remplit pas les barres antérieures.
- Poids propres, périodes et dénominateurs : aucun remplacement d'un poids
  absent par la part d'un groupe, une répartition égale ou zéro.
- Historique d'identité/classification pour les 142, fins de contrats,
  archives primaires complètes et les 38 lignes héritées encore en attente.
- Consulter `economic-gnn-20251014-20261014-v5/audit/` pour les masques et
  NaN par ticker/feature, puis préparer le benchmark avec sélection TRAIN
  uniquement et opt-in explicite au replay non-PIT.

## État v4 archivé

La [recherche complémentaire](../../../src/pfe/graph/us-economic-gnn.md) ajoute 105 sources
officielles et 185 assertions revérifiées. Les 142 tickers ont désormais au
moins un fait dans le corpus ; cela ne certifie pas une couverture complète.
Les 56 features sont produites sur la grille hourly annuelle.

Le replay de publication observe 125 tickers au moins une fois sur l'année,
115 avec un réseau nommé ; en fin de pilote, respectivement 109 et 100.
Les tableaux ci-dessous sont **l'inventaire v3 conservé pour traçabilité**,
pas une liste actuelle de 98 tickers encore vierges.

Priorités restantes :

- Publications datées et récentes pour les 33 tickers non observés en fin de
  replay ; liste exacte dans `economic-gnn-20251014-20261014-v4/remaining_work.json`.
- Relations commerciales nommées pour les observations encore anonymes,
  sociales, quantitatives ou seulement annoncées ; pas une course au seul
  indicateur « un fait par ticker ».
- Historique certifié des identités et classifications pour les 142 ; archives
  complètes, états successifs, fins de contrats et poids économiques propres.
- Les 38 lignes v3 en attente restent dans `inherited_review_queue.parquet`.
  Une nouvelle assertion vérifiée ne valide pas toute une ancienne ligne.
- Avant benchmark : choix explicite des canaux, traitement des masques,
  sélection des features et normalisation sur TRAIN uniquement. Le replay
  disponible est exploratoire non-PIT, pas un backtest causal certifié.

## Inventaire v3 archivé

État du **15 octobre 2026**, après import contrôlé du
[rapport fourni](../../../deep-research-report.md). Implémentation et conventions :
[faits économiques v3](../../../src/pfe/graph/us-economic-facts.md).

## Ce qui est réellement disponible

44/142 tickers possèdent au moins un fait économique revérifié, y compris
des concentrations ou expositions sans contrepartie nommée. Aucun n'est
déclaré complètement couvert. Les classifications sectorielles actuelles
existent pour tous ; leur historique qualifié n'est pas fourni par le rapport.

Le tableau du rapport annonçait 43 tickers. Apple est pourtant une contrepartie
nommée de Qualcomm, et Verizon apparaît dans l'événement télécom 2026.
Inversement, Williams reste en attente de revérification de ses deux lignes.
D'où **44 documentés et 98 non documentés dans la base vérifiée**, et non un
import automatique des 142 entreprises.

## 98 tickers sans fait économique vérifié

| Groupe | Tickers | À rechercher en priorité |
| --- | --- | --- |
| Technologie, 7 | ADI, CSCO, HPQ, MCHP, MRVL, MSTR, TXN | Fabricants/fonderies, assemblage, licences, clients nommés et concentration, intrants. Ne pas confondre HPQ et HPE. |
| Consommation cyclique, 11 | BKNG, EBAY, F, GME, HD, LOW, MAR, ROST, SBUX, TJX, YUM | Constructeurs, composants, fournisseurs, distributeurs, franchises, partenaires logistiques et de plateformes. |
| Consommation défensive, 10 | CL, COST, GIS, HSY, KMB, MDLZ, MO, PEP, PG, TGT | Emballages, intrants agricoles, fabricants, distributeurs, concentration et géographie. |
| Énergie, 3 | COP, WMB, XOM | Clients/fournisseurs, transport, infrastructures, expositions matière ; WMB : revérifier les deux pistes déjà fournies. |
| Finance, 15 | AXP, BAC, BLK, C, COF, GS, JPM, MCO, MS, PNC, SCHW, SPGI, STT, USB, WFC | Participations, filiales, infrastructures de paiement/clearing, contreparties publiées, expositions sectorielles/pays. |
| Santé, 18 | ABT, AMGN, BIIB, BSX, CI, CVS, DHR, ELV, GILD, HUM, ISRG, JNJ, LLY, MDT, MRK, SYK, TMO, UNH | Licences, alliances, CDMO/fabricants, distributeurs, dispositifs, réseaux assureurs/prestataires et poids économiques. |
| Industrie, 15 | CAT, CSX, DE, EMR, ETN, FDX, GD, HON, MMM, NOC, NSC, PH, UNP, UPS, WM | Donneurs d'ordre, sous-traitants, composants, contrats publics/privés, transport et maintenance. |
| Matériaux, 6 | APD, FCX, NEM, NUE, SHW, STLD | Matières fabriquées/consommées, clients industriels, approvisionnements et dépendances énergétiques. |
| Immobilier, 6 | AMT, DLR, O, PLD, PSA, SPG | Locataires nommés/concentration, types d'actifs, géographie, partenaires réseau/cloud, fourniture électrique. |
| Utilities, 7 | AEP, D, DUK, EXC, NEE, SO, SRE | Contreparties et contrats d'achat, combustibles, mix de production, territoires et régulateurs. Aucun fait retenu dans le dernier rapport. |

Hors WMB, ces **97 tickers** n'avaient pas de fait retenu dans le tableau du
rapport et ne sont pas devenus couverts comme Apple ou Verizon. Absence de
preuve ici ne signifie jamais absence d'activité ou de relation réelle.

Communication : tous les tickers ont désormais au moins une piste revérifiée,
mais DIS/CMCSA/NFLX reposent notamment sur une publication 2020 et VZ sur un
événement en fin de période. Il faut encore documenter leur état initial et
leur activité pendant le pilote ; le secteur n'est pas considéré complet.

## Priorités : ce que le rapport ne résout pas

| Priorité | Donnée à récupérer | Condition d'admission |
| --- | --- | --- |
| P0 | Historique secteur/industrie et changements de périmètre | Émetteur, ancienne/nouvelle classification, dates d'effet, date/URL de publication. Besoin pour les 142, pas seulement les tickers sans liens. |
| P0 | Historique d'identité | Nœud entreprise vs instrument, CIK/LEI/ISIN si disponibles, classes d'actions, alias, fusions et cissions. Quelques cas textuels ne constituent pas un security master. |
| P0 | Preuves utilisables dans le temps | URL directe, document exact, section/page/extrait, date et heure de publication si attestées ; archive originale et empreinte. Réception actuelle conservée, jamais rétrodatée. |
| P1 | Mises à jour 2025–2026 et ruptures de relation | Rapports plus récents déjà disponibles au début du pilote, nouvelles annonces, clôtures, résiliations, cessions et changements de contrepartie. Aucun forward-fill indéfini de FY2024. |
| P1 | Relations nommées dans les secteurs faibles | Utilities, finance, santé, industrie, retail ; rechercher les contreparties nommées plutôt que déduire un fournisseur depuis une activité générique. |
| P2 | Poids économiques propres | Mesure, période, unité, dénominateur, seuil/approximation/intervalle ; ne pas mélanger profits, coûts, CA, capital et production. |
| P2 | Géographies et segments plus complets | Part couverte et part non renseignée explicites, catégories qui se recouvrent identifiées ; pas de HHI exact sur une partition incomplète. |

Avec l'expiration prudente de **550 jours**, seuls 13 tickers restent observés
à la fin du pilote. Ce seuil ne prouve pas que les anciens accords ont pris
fin : il montre que le corpus manque de publications récentes. Accumuler de
nouveaux liens statiques sans actualiser les anciens ne résout pas ce problème.

Les 44 tickers déjà touchés demandent donc eux aussi un complément. L'objectif
n'est pas d'atteindre « un lien par ticker », mais un état documentaire suivi
dans le temps avec provenance et dénominateurs cohérents.

## Lignes du rapport encore à instruire

`review_queue.parquet` contient **38 lignes** : 24 faits non revérifiés,
sept faits partiels, six lignes d'identité et un événement non revérifié.

| Lignes du rapport | Complément attendu |
| --- | --- |
| 35–40 | Preuves primaires des identités Alphabet/Berkshire, du spin-off GE et de l'alias Walmart ; chronologie juridique exacte. |
| 63–64 | AMAT : preuve FY2022 pour Intel ; distinguer part du segment et ventilation interne 68/28/4. |
| 69 | MU : définitions du siège client, destination d'expédition, volume ou revenu et période. |
| 73–75 | Intel–UMC, concurrence foundry et Adobe–Microsoft 2024 : URL et état daté propres, sans réutiliser comme preuve un communiqué d'une autre année. |
| 77–81 | Intégrations AWS, Oracle–Azure, distribution multicloud, investissement Microsoft–OpenAI ; dates annonce/GA distinctes. La relation Oracle–Google est admise au 11 juin 2024, pas son chiffre de 12 implantations. |
| 106, 113–114, 117–118 | Coca-Cola embouteilleurs ; Pfizer–BioNTech ; définition du 32 % Regeneron ; coûts CRISPR et licence Editas. Ne pas extrapoler depuis une alliance voisine. |
| 123–126 | Spirit fournisseur, motorisation GE, annonce d'acquisition et financement Boeing : contrats/périmètres séparés. La clôture du 8 décembre 2025 est déjà admise. |
| 136–137 | WMB : concentration des dix clients et filiale Transco ; document primaire complet à revérifier. |
| 138–139, 142–144 | Valero : catégories d'approvisionnement ; Linde : pourcentages de segments, intrants exacts et minimums contractuels. Seules les parties revérifiées sont admises. |
| 145–146 | Berkshire : conserver la preuve historique 92 % avec sa période, puis la transition ; état actualisé 100 % BHE déjà admis. Documenter séparément GEICO. |
| 149–150, 163 | Equinix : nombre/concentration de clients et électricité ; Linde : valeur et publication du minimum contractuel 2025, pas seulement sa date comptable. |

Les URL de 31 documents ont été reconstituées dans la curation ; une référence
de citation privée du rapport ne doit pas être recyclée comme URL. Les parties
non revérifiées restent candidates même si une autre assertion du même
document est déjà acceptée.

## Features à calculer, pas à chercher sur Internet

Les degrés documentés et concentrations observées ont leurs premiers agrégats.
Après qualification de la couverture : voisins communs, chemins à deux sauts,
centralités par type, changements de réseau et propagation d'exposition.
Ils seront calculés seulement sur le graphe disponible avant chaque décision.

Corrélations, bêtas et autres poids statistiques restent un autre canal, calculé
sur les prix passés. Aucun chiffre de corrélation ne prouve un contrat client/
fournisseur. Couverture, constantes et corrélations entre features seront
sélectionnées sur TRAIN uniquement avant un futur benchmark.
