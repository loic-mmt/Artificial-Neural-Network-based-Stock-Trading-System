# GNN US : continuation de la recherche par ticker

Version v5 conservée pour traçabilité. La [recherche v6](us-economic-gnn-research-v6.md)
ajoute les neuf contreparties manquantes et des preuves plus anciennes.

Je complète la [version v4](us-economic-gnn.md) sans réécrire ses sorties.
La [curation v3](../../../../configs/data/archive/us_economic_gnn_v3.json) est un **delta** :
36 sources officielles, 63 assertions et 20 mesures supplémentaires.
La version produite est `economic-gnn-20251014-20261014-v5`.

Même période : **14 octobre 2025 inclus au 14 octobre 2026 exclu**,
142 actions, grille hourly originale. Aucun appel LSE, téléchargement
d'options, entraînement ou modification des features PFE historiques.

## Admission des preuves

Je commence par les 17 tickers sans observation admissible sur l'année v4,
puis complète les 33 sans observation en fin de pilote. Chaque assertion
conserve une source officielle, son locateur, une date de publication
attestée et sa date réelle de réception. Pour les dépôts SEC, la date de
dépôt est utilisée ; ni la fin de période comptable ni une date de signature
ne deviennent automatiquement une date de publication.

Les pages non datées et les preuves périmées restent dans la provenance.
Une publication nouvelle confirme uniquement son périmètre : elle ne
rafraîchit pas tous les anciens contrats du même ticker.

`publication_proxy` demeure **exploratoire, non-PIT**. Il attend le minuit
New York suivant la publication et conserve la censure documentaire de
550 jours. L'historique `strict` reste masqué ; réduire ses NaN avec les
informations récupérées aujourd'hui constituerait une fuite temporelle.

## Les 17 tickers prioritaires

| Ticker | Preuve retenue et publication | Limite conservée |
| --- | --- | --- |
| ADI | [ABB / Ethernet-APL](https://www.analog.com/en/signals/articles/abb-ethernet-apl.html), 07/01/2026 ; [Siemens / Catalyst](https://www.analog.com/en/signals/videos/360-degree-relationship-with-adi-siemens.html?contentZone=true), 25/02/2025 | Co-développement ; aucun montant d'approvisionnement. L'ancien accord TSMC n'est pas redaté. |
| AMGN | [10-K FY2025](https://www.sec.gov/Archives/edgar/data/318154/000031815426000010/amgn-20251231.htm), 13/02/2026 : UCB / EVENITY, AstraZeneca / TEZSPIRE | Partage 50/50 propre aux collaborations ; pas 50 % du CA d'Amgen. |
| C | [Lancement Globe avec American Airlines et Mastercard](https://www.citigroup.com/global/news/press-release/2025/american-airlines-citi-launch-citi-aadvantage-globe-mastercard), 19/10/2025 | Produit lancé ; transfert du portefeuille Barclays non déclaré terminé. |
| CMCSA | [StreamStore / StreamSaver](https://corporate.comcast.com/press/releases/xfinity-streamstore-smarter-simpler-way-discover-manage-enjoy-entertainment), 23/07/2025 : Netflix et Apple TV+ | Distribution ; Peacock n'est pas un émetteur indépendant. |
| COP | [10-Q T2 2025](https://www.sec.gov/Archives/edgar/data/1163165/000116316525000042/cop-20250630.htm), 07/08/2025 : APLNG 47,5 %, Port Arthur 30 %, QatarEnergy | Capital de véhicules précis ; Port Arthur n'est pas déjà producteur. |
| COST | [10-K FY2025](https://www.sec.gov/Archives/edgar/data/909832/000090983225000101/cost-20250831.htm), 08/10/2025 : Citibank, émetteur exclusif US | Exclusivité du co-brand US, pas de toutes les activités Costco. |
| DIS | [Accord YouTube TV](https://thewaltdisneycompany.com/news/the-walt-disney-company-announces-multi-year-distribution-agreement-with-youtube/), 14/11/2025 | Rétablissement effectif des chaînes ; pas de poids de revenu publié. |
| FCX | [Rapport FY2025](https://s22.q4cdn.com/529358580/files/doc_financials/annual/AR_2025.pdf), dépôt 13/02/2026 : PTFI 48,76 %, PT Smelting et Mitsubishi Materials | Contrôle comptable, capital et ancienne attribution économique ne sont pas interchangeables. |
| GILD | [Résultats ISLEND avec Merck](https://investors.gilead.com/news/news-details/2026/Gilead-and-Merck-Announce-Positive-Topline-Results-From-Two-Phase-3-Studies-Evaluating-IslatravirLenacapavir-an-Oral-Once-Weekly-HIV-Treatment/default.aspx), 08/06/2026 | Collaboration clinique active ; régime encore expérimental dans cette source. |
| HSY | [10-K FY2025](https://www.sec.gov/Archives/edgar/data/47111/000162828026008586/hsy-20251231.htm), 17/02/2026 : McLane | ≈27 % des ventes et ≈16 % des créances : deux dénominateurs. Pas un poids Walmart. |
| MCHP | [Démonstration avec Micron](https://ir.microchip.com/news-events/press-releases/detail/1407/microchip-technology-in-collaboration-with-micron-technology-demonstrates-high-performance-pcie-gen-6-storage-architecture-for-ai-and-data-center-infrastructure), 04/08/2026 ; [Holoscan](https://www.microchip.com/en-us/about/news-releases/products/microchip-advances-edge-ai-sensor-connectivity-with-rev-2-0-polarfire-fpga-ethernet-sensor-bridge), 11/08/2026 | Micron : collaboration technique. NVIDIA : exposition technologique, pas contrat de fourniture déduit. |
| MO | [10-K FY2025](https://www.sec.gov/Archives/edgar/data/764180/000076418026000017/mo-20251231.htm), 25/02/2026 : Horizon / Japan Tobacco, intérêt économique 75 % | JV existante ; aucune commercialisation Ploom US ni fourniture déjà active déduite. |
| NFLX | [Point sur la publicité](https://about.netflix.com/en/news/netflix-third-season-of-ads-and-a-look-ahead-at-whats-next-uk), 05/11/2025 : plateformes programmatiques et LiveRamp | Accès publicitaire, pas parts de revenus égales entre partenaires. |
| SHW | [Fournisseur primé par Lowe's](https://corporate.lowes.com/newsroom/press-releases/lowes-announces-2025-vendor-partners-year-10-14-25), 14/10/2025 | Le [rappel du 13/10/2026](https://corporate.lowes.com/newsroom/press-releases/lowes-announces-2026-vendor-partners-of-year) est trop tardif pour la fin du pilote avec notre horloge. |
| SRE | [Partenariat Port Arthur avec COP](https://www.conocophillips.com/news-media/story/conocophillips-further-expands-lng-business-with-additional-gulf-coast-offtake-agreement/), 21/08/2025 | Partenariat existant ; offtake Phase2 de 4 Mt/an sur 20 ans = livraisons futures, hors topologie active. |
| SYK | [Lettre Stryker / Medline](https://www.medline.com/media/assets/pdf/vendor-list/Stryker_CHG_letter_(003).pdf), 11/12/2025 | Distribution de lingettes Sage CHG ; aucune exclusivité inventée. L'annonce CMR reste distincte. |
| TJX | [10-K Synchrony FY2025](https://investors.synchrony.com/filings-regulatory/sec-filings/all-sec-filings/content/0001601712-26-000006/syf-20251231.htm), 06/02/2026 | Les 54 % d'intérêts/commissions et 52 % de créances concernent cinq programmes ensemble, jamais TJX seul. |

## Autres tickers repris

| Ticker | Preuve retenue et publication | Limite conservée |
| --- | --- | --- |
| AEP | [Projet approuvé / accord Bloom](https://pr.aep.com/news/stories/read/10262/PUCO-Approves-Onsite-Power-Project-for-Data-Centers-), 05/06/2025 | Cadre d'approvisionnement existant ; installations AWS/Cologix encore projetées. |
| BRK-B | [Rapport FY2025](https://www.berkshirehathaway.com/2025ar/2025ar.pdf), dépôt 02/03/2026 : McLane | Filiale distincte. Parts de clients mesurées sur le CA McLane, pas Berkshire. |
| D | [10-K FY2025](https://s2.q4cdn.com/510812146/files/doc_downloads/2026/2025-Combined-Form-10-K-FINAL-FILED.pdf), 23/02/2026 : Valley Link avec AEP et FirstEnergy | Accord de JV existant ; lignes électriques non déclarées achevées. |
| EMR | [TotalEnergies / Aspen Technology](https://www.emerson.com/en/corporate/news/2025/totalenergies-emerson-sign-strategic-collaboration-to-boost-value-of-industrial-data), 22/07/2025 | Aspen Technology n'est pas Aspen Aerogels. |
| GD | [Commande Electric Boat / Navy](https://www.gd.com/Articles/2025/04/30/general-dynamics-electric-boat-awarded-%2412-billion-contract-modification-for-va-class-submarines), 30/04/2025 | 12,4 Md$ de modifications contractuelles, pas de CA réalisé sur l'année. |
| MCD | [Edge avec Google en exploitation](https://corporate.mcdonalds.com/corpmcd/our-stories/article/digitizing-the-arches.html), 14/08/2025 | Confirmation opérationnelle nouvelle ; pas simple redatation du communiqué 2023. |
| MRVL | [Microsoft / Utimaco, Azure Payment HSMv2](https://investor.marvell.com/news-events/press-releases/detail/1033/microsoft-marvell-and-utimaco-to-deliver-industry-first-secure-cloud-scale-payments-solution), 17/09/2026 | Préversion publique, pas déploiement généralisé. Ancien contrat AWS non rafraîchi. |
| MS | [Carta](https://carta.com/blog/carta-morgan-stanley-wealth-management-partnership/), 17/09/2025 | Exclusivité de plateforme US dans un périmètre IPO précis ; gestion de patrimoine préférée, pas universellement exclusive. |
| NEM | [Nevada Gold Mines / Barrick](https://www.barrick.com/English/news/news-details/2025/nevada-gold-mines-and-komatsu-launch-first-of-Its-kind-autonomous-haulage-partnership-in-the-US/default.aspx), 31/07/2025 | Intérêt Newmont 38,5 % dans NGM. Pas de contrat parent Newmont/Komatsu déduit. |
| REGN | [Alliance Sanofi étendue](https://newsroom.regeneron.com/news-releases/news-release-details/regeneron-and-sanofi-expand-global-alliance-multiple-next), 01/10/2026 | Accords de recherche/licence, pas approbation des nouveaux candidats. |
| RTX | [Collins / ST Engineering](https://www.rtx.com/news/news-center/2026/09/23/st-engineering-and-rtxs-collins-aerospace-deepen-collaboration-on-aircraft-component-support), 23/09/2026 | Trois accords de support ; aucun montant extrapolé. |
| TGT | [10-K FY2025](https://www.sec.gov/Archives/edgar/data/27419/000002741926000016/tgt-20260131.htm), 11/03/2026 : Apple, Starbucks, CVS | La fin incertaine d'Ulta en août reste censurée ; elle ne contamine pas les autres accords. |
| VLO | [10-Q Darling T2 2026](https://www.sec.gov/Archives/edgar/data/916540/000091654026000023/dar-20260704.htm), 07/08/2026 : Diamond Green Diesel | JV 50/50 ; capital du véhicule, pas revenu groupe. |
| VRTX | [10-K FY2025](https://investors.vrtx.com/static-files/ee741e5e-ad45-499b-9e61-e239f34ec3b7), 13/02/2026 : CRISPR | Accord CASGEVY maintenu séparé des autres programmes de recherche. |
| WMB | [Rapport FY2025](https://investor.williams.com/static-files/f8b3ba6b-eaf5-4af0-8685-e803764862dc), dépôt 24/02/2026 : Transco et Northwest Pipeline | Propriété indirecte à 100 %. Cela ne valide pas de nouveaux contrats clients Shell/Chevron. |
| YUM | [NVIDIA](https://blogs.nvidia.com/blog/yum-brands-ai-podcast/), 30/04/2025 ; McLane dans le rapport Berkshire ci-dessus | 500 restaurants = objectif ; 13,3 % = part de Yum dans le CA McLane, pas dépense de Yum. |

## Résultat de la production v5

| Mesure | v4 | v5 |
| --- | ---: | ---: |
| Tickers observés au moins une fois sur l'année | 125 / 142 | **142 / 142** |
| Tickers avec réseau nommé au moins une fois | 115 / 142 | **133 / 142** |
| Tickers observés en fin de pilote | 109 / 142 | **142 / 142** |
| Tickers avec réseau nommé en fin de pilote | 100 / 142 | **133 / 142** |
| Faits économiques, toutes versions documentaires | 315 | 378 |
| Faits totaux, classifications et instruments compris | 740 | 803 |
| Mesures séparées par unité/dénominateur | 114 | 134 |
| Entités | 522 | 550 |
| Sidecars / features numériques / lignes | 142 / 56 / 525 136 | 142 / 56 / 525 136 |
| États documentaires calculés | 164 | 206 |
| Taille des Parquets hourly | 18,73 Mio | 19,56 Mio |
| Cellules NaN sur les 56 colonnes | 10 063 284 | **7 133 639** |
| Fraction de cellules NaN | 34,22 % | **24,26 %** |
| Historique de classification certifié | 0 / 142 | 0 / 142 |

V5 occupe exactement **20 511 525 octets** pour les sidecars hourly.
L'audit mesure **2 929 645 cellules NaN → valeur**, aucune valeur → NaN,
soit **29,11 % des NaN initiaux retirés**. Les masques ne sont pas comptés
comme des valeurs nouvellement renseignées : ils étaient déjà numériques.
Le nombre de barres observées augmente de 67 933 ; celui des barres avec
réseau nommé augmente de 68 169. Aucune barre auparavant observée n'est perdue.

Les 17 tickers prioritaires ont désormais au moins une observation admise
sur l'année ; cela ne signifie pas qu'ils sont renseignés sur chaque barre.
Les neuf tickers sans réseau nommé admissible en fin de replay sont **ABT,
APD, COF, GIS, ISRG, NKE, PSA, SPG et UNH**. Ils ont des faits, mais pas
nécessairement un lien commercial actif nommé dans les familles autorisées.

## Production et contrôle

Les faits, sources, mesures, identités et restrictions hérités de v4 sont
conservés à l'identique. Le lanceur accepte désormais une version déjà
enrichie comme parent : il ne réinitialise plus ses familles d'arcs, ses
états, ses fins incertaines ou ses premières réceptions.

```powershell
.\.venv\Scripts\python.exe scripts\pfe\graph\build_us_economic_gnn.py --resume
.\.venv\Scripts\python.exe scripts\pfe\graph\validate_us_economic_gnn.py
.\.venv\Scripts\python.exe scripts\pfe\graph\audit_us_economic_gnn.py
```

Les chemins par défaut ciblent v4 → v5 et la curation delta v3. Reprendre v5
vérifie les empreintes sans recalculer les features. Reproduire v4 nécessite
son ancienne recette et son ancienne version de code ; ses sorties restent
consultables et vérifiables sans reconstruction.

L'audit compare les valeurs réellement produites, pas seulement les nombres
de sources :

- `audit/ticker_research.parquet` : 142 tickers, sources nouvelles, premières
  observations, barres gagnées/perdues et NaN avant/après.
- `audit/feature_missingness.parquet` : 56 colonnes, NaN et transitions
  NaN → valeur / valeur → NaN, sans confondre les masques avec des mesures.
- `audit/research.json` : synthèse et vérification des enregistrements
  hérités, y compris les 38 anciennes lignes toujours en attente.

Les suites ciblées passent : **105 tests** dans l'environnement projet,
**76** dans l'environnement PFE ; **152 cas distincts** après dédoublonnage.

Le contrôle réel `validation.json` passe : 142 fichiers, 525 136 clés
inchangées, float32, aucune infinité, 24 comparaisons as-of directes,
classes GOOG/GOOGL cohérentes et historique strict masqué. L'audit confirme
l'identité de tous les faits, mesures, sources, entités et instruments hérités,
ainsi que de la file de revue. Les six scripts PFE/options figés conservent
leurs empreintes. La reprise complète conserve les **171 Parquets** sans
réécriture ni recalcul.

## Inconnues qui ne doivent pas disparaître

Un réseau documentaire nommé n'est pas un inventaire exhaustif des clients,
fournisseurs ou expositions. Les contrats confidentiels, leur poids économique,
les dates de fin non publiées et l'historique sectoriel certifié restent
inconnus. Les arcs de filiales et de recherche sont typés : ils ne remplacent
pas des commandes ou des recettes commerciales.

Les mesures restent liées à leur période et à leur dénominateur. Aucun
pourcentage manquant n'est remplacé par un poids uniforme, par zéro, ou par
la part d'un groupe de contreparties. Les masques restent nécessaires avant
toute sélection de features ou tout benchmark.
