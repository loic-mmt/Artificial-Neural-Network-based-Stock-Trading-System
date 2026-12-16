# Extension du rapport — identité, relations économiques et actualisation 2025–2026

## Périmètre et résultat de cette passe

Cette passe repart des **98 tickers que tu avais classés comme sans fait économique vérifié**. J'ai appliqué une règle stricte : une simple appartenance sectorielle, une activité générique ou une relation supposée à partir du produit n'est pas transformée en arc. Une contrepartie doit être nommée, ou bien le fait doit constituer une exposition économique chiffrée ou structurelle suffisamment explicite.

La date de réception de **toutes les preuves collectées dans cette passe est le 15/10/2026**. Elle ne doit donc jamais être rétrodatée à la date de publication du document. Pour ta règle d'expiration de 550 jours, le seuil mécanique au 15/10/2026 est le **13/04/2025** : une preuve plus ancienne sans durée contractuelle explicite, date de fin ou confirmation ultérieure ne doit pas être prolongée jusqu'à la fin du pilote.

| Indicateur | Résultat de cette passe | Interprétation |
|---|---:|---|
| Tickers prioritaires examinés | 98 | Les 98 encore non documentés dans ton état précédent |
| Tickers auxquels cette passe ajoute au moins un fait économique vérifié | **52** | Relation nommée, événement structurel ou exposition quantitative ; certaines preuves anciennes ne sont toutefois pas valides jusqu'à la fin du pilote |
| Tickers restant sans nouveau fait économique suffisamment vérifié | **46** | À laisser sans arc nouveau pour l'instant |
| Couverture brute après fusion avec les 44 précédents | **jusqu'à 96/142** | 44 + 52, avant filtre temporel ; **cela ne signifie pas 96 tickers actifs en fin de pilote** |
| Ancrages émetteur juridique + CIK directement récupérés dans l'extraction SEC de cette passe | **54/98** | Utile pour normaliser les nœuds ; les autres restent `NaN` dans cette passe plutôt que d'être reconstruits de mémoire |
| Historique complet de classification secteur/industrie pour les 142 | **non atteint** | Il serait erroné de convertir tes groupes de travail en classification historique officielle |
| LEI/ISIN systématiquement vérifiés | **non atteint** | `NaN` tant qu'une source primaire indépendante n'a pas été récupérée |

Le fichier `company_tickers.json` de la SEC constitue un bon ancrage **courant** ticker→émetteur→CIK, mais pas un historique point-in-time des classifications ni, à lui seul, un historique des changements d'émetteur. Il ne faut donc pas propager automatiquement le CIK actuel vers les observations historiques. Source SEC directe : `https://www.sec.gov/files/company_tickers.json`. citeturn0view0turn1view0

Une conséquence importante pour ton modèle : la règle des 550 jours doit être un **fallback de censure**, pas remplacer une information contractuelle explicite. Une collaboration annoncée pour cinq ou huit ans doit conserver cette durée connue ; à l'inverse, une annonce ancienne disant seulement « partnership » ne justifie pas une prolongation automatique.

## Identités juridiques et normalisation des nœuds

Les lignes suivantes sont des **ancrages courants SEC**, pas encore un historique complet. `NaN` pour LEI/ISIN signifie ici « non vérifié dans cette passe », pas « identifiant inexistant ». Les noms sont conservés au plus près du libellé de l'émetteur dans l'extraction SEC. citeturn1view0

| Ticker | Émetteur juridique courant récupéré | CIK | LEI | ISIN | Date publication source | Date réception | Usage recommandé |
|---|---|---:|---|---|---|---|---|
| ADI | ANALOG DEVICES INC | 6281 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| CSCO | CISCO SYSTEMS, INC. | 858877 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| MRVL | Marvell Technology, Inc. | 1835632 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| TXN | TEXAS INSTRUMENTS INC | 97476 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| BKNG | Booking Holdings Inc. | 1075531 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| LOW | LOWES COMPANIES INC | 60667 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| MAR | MARRIOTT INTERNATIONAL INC /MD/ | 1048286 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| SBUX | STARBUCKS CORP | 829224 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| TJX | TJX COMPANIES INC /DE/ | 109198 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| COST | COSTCO WHOLESALE CORP /NEW | 909832 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| MDLZ | Mondelez International, Inc. | 1103982 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| MO | ALTRIA GROUP, INC. | 764180 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| PEP | PEPSICO INC | 77476 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| COP | CONOCOPHILLIPS | 1163165 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| WMB | WILLIAMS COMPANIES, INC. | 107263 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| AXP | AMERICAN EXPRESS CO | 4962 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| BLK | BlackRock, Inc. | 2012383 | NaN | NaN | NaN | 2026-10-15 | **Ne pas appliquer rétrospectivement sans historique de réorganisation** |
| C | CITIGROUP INC | 831001 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| COF | CAPITAL ONE FINANCIAL CORP | 927628 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| GS | GOLDMAN SACHS GROUP INC | 886982 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| MCO | MOODYS CORP /DE/ | 1059556 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| PNC | PNC FINANCIAL SERVICES GROUP, INC. | 713676 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| SCHW | SCHWAB CHARLES CORP | 316709 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| SPGI | S&P Global Inc. | 64040 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| USB | US BANCORP DE | 36104 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| WFC | WELLS FARGO & COMPANY/MN | 72971 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| ABT | ABBOTT LABORATORIES | 1800 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| AMGN | AMGEN INC | 318154 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| CVS | CVS HEALTH Corp | 64803 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| DHR | DANAHER CORP /DE/ | 313616 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| ELV | Elevance Health, Inc. | 1156039 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| GILD | GILEAD SCIENCES, INC. | 882095 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| ISRG | INTUITIVE SURGICAL INC | 1035267 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| MDT | Medtronic plc | 1613103 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| SYK | STRYKER CORP | 310764 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| TMO | THERMO FISHER SCIENTIFIC INC. | 97745 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| CSX | CSX CORP | 277948 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| DE | DEERE & CO | 315189 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| EMR | EMERSON ELECTRIC CO | 32604 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| ETN | Eaton Corp plc | 1551182 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| GD | GENERAL DYNAMICS CORP | 40533 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| MMM | 3M CO | 66740 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| PH | Parker-Hannifin Corp | 76334 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| UNP | UNION PACIFIC CORP | 100885 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| UPS | UNITED PARCEL SERVICE INC | 1090727 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| WM | WASTE MANAGEMENT INC | 823768 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| FCX | FREEPORT-MCMORAN INC | 831259 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| NEM | NEWMONT Corp /DE/ | 1164727 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| SHW | SHERWIN WILLIAMS CO | 89800 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| AMT | AMERICAN TOWER CORP /MA/ | 1053507 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| PLD | Prologis, Inc. | 1045609 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| DUK | Duke Energy CORP | 1326160 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| NEE | NEXTERA ENERGY INC | 753308 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |
| SO | SOUTHERN CO | 92122 | NaN | NaN | NaN | 2026-10-15 | Ancre identité courante |

**GOOG/GOOGL doit rester un cas à deux couches.** Dans le graphe économique, une relation avec Google Cloud ou Google ne doit pas être dupliquée sur deux entreprises : l'arc économique est attaché au même groupe/émetteur économique, tandis que GOOG et GOOGL restent deux instruments distincts dans la couche marché. La règle que tu avais donnée est donc correcte : ne jamais compter une collaboration Google Cloud deux fois uniquement parce qu'Alphabet possède deux classes cotées.

Pour l'historique de classification, je ne recommande **aucune ingestion à ce stade** à partir des libellés « Technologie », « Finance », etc. du tableau d'univers. Ce sont de bonnes partitions de travail, mais elles ne constituent pas une preuve point-in-time de GICS, SIC, NAICS ou d'une autre taxonomie officielle. Le JSON SEC ci-dessus ne contient d'ailleurs pas cette information. citeturn0view0turn1view0

## Relations économiques vérifiées

Dans les tables suivantes, **date de réception = 2026-10-15 pour chaque ligne**. `NaN` est conservé dès que la durée, le montant ou le dénominateur exact n'est pas publié. « Historique seulement » signifie qu'un fait a bien existé, mais qu'il ne faut pas le considérer actif au 15/10/2026 sans autre preuve.

| Ticker(s) couvert(s) | Contrepartie | Relation vérifiée | Publication | Début / fin économique | Poids publié / dénominateur | Statut exploitable au 15/10/2026 | Source officielle |
|---|---|---|---|---|---|---|---|
| CSCO | NVIDIA | Cisco et NVIDIA ont annoncé en février 2025 l'élargissement de leur partenariat pour les infrastructures d'IA d'entreprise ; Cisco a continué de publier des intégrations liées à NVIDIA en 2025. | 2025-02-25 + actualisations 2025 | Début exact NaN ; fin NaN | NaN | Relation vérifiée ; éviter d'utiliser seulement la preuve de février pour prolonger l'état, privilégier les actualisations ultérieures | citeturn2search1turn2search5turn2search13 |
| HPQ | AMD, Intel, Qualcomm | HP publie des plateformes PC 2026 proposées avec des processeurs de ces trois fournisseurs. Il s'agit d'une exposition technologique/composants nommée ; cela ne prouve pas à lui seul un contrat d'approvisionnement direct HP↔chaque fondeur. | 2026-01-05 | Produits 2026 ; fin NaN | NaN | Actuel/frais | citeturn2search6turn2search10 |
| MCHP | TSMC / JASM | Microchip a annoncé une extension de sa relation de fabrication avec TSMC/JASM, notamment de la capacité spécialisée 40 nm à Kumamoto. | 2024-04-08 | NaN | Technologie 40 nm ; capacité quantitative NaN | **Historique vérifié**, mais preuve trop ancienne pour prolongation prudente jusqu'au 15/10/2026 sans refresh spécifique | citeturn2search3turn2search7 |
| MRVL | Amazon Web Services | Marvell et AWS ont annoncé une collaboration de cinq ans couvrant notamment les produits de connectivité/custom AI pour les data centers AWS et l'utilisation d'AWS par Marvell pour certains workflows de conception. | 2024-12-02 | Durée publiée : 5 ans ; dates contractuelles exactes NaN | 5 ans | La durée explicite est plus informative que la règle générique des 550 jours ; fin exacte à laisser NaN | citeturn3search0turn3search27 |
| TXN | U.S. Department of Commerce | Texas Instruments a obtenu un accord CHIPS pouvant atteindre $1,6 Md pour soutenir ses investissements de fabrication aux États-Unis. | 2024-12-20 | Échéancier détaillé NaN | **jusqu'à $1,6 Md**, unité USD, plafond d'aide | Historique contractuel vérifié ; ne pas supposer les décaissements ni leur calendrier | citeturn3search3 |
| TXN | NaN — exposition interne | TI a annoncé en 2025 un plan d'investissement de plus de $60 Md dans sept fabs américaines. | 2025 | Multi-années ; fin NaN | **>$60 Md ; 7 fabs** | Exposition/capacité fraîche, pas un arc client-fournisseur | citeturn3search6 |
| BKNG | Etraveli Group | Booking.com et Etraveli ont étendu leur partenariat commercial dans les vols ; le communiqué indique que la relation remonte à 2019 et que l'extension porte sur huit ans. | 2025-06-12 | Relation depuis 2019 ; extension 8 ans ; fin calendaire exacte NaN | Durée 8 ans | Actif selon durée publiée | citeturn4search0 |
| BKNG | Ryanair | Booking.com et Ryanair ont annoncé un partenariat permettant l'intégration des vols Ryanair dans l'offre Booking.com. | 2025-08-26 | 2025 ; fin NaN | NaN | Frais au seuil 550 jours | citeturn4search16 |
| EBAY | Klarna | eBay et Klarna ont approfondi leur partenariat stratégique et étendu les solutions de paiement/financement, dont aux États-Unis. | 2025-04-23 | NaN | NaN | Frais au 15/10/2026 | citeturn4search1turn4search5 |
| HD | Google Cloud | Home Depot a annoncé début 2026 l'élargissement de son partenariat stratégique avec Google Cloud autour de l'IA et de l'expérience client/opérations. | 2026-01-11 | NaN | NaN | Frais | citeturn5search6 |
| HD | Uber Eats, DoorDash, Instacart | Home Depot avait annoncé la distribution de produits issus de plus de 2 000 magasins par ces plateformes de livraison. | 2025-01-22 | 2025 ; fin NaN | **>2 000 magasins** | Fait historique vérifié ; cette seule publication expirerait le **26/07/2026** sous ton fallback 550 jours | citeturn5search0 |
| LOW | Wing, DoorDash | Lowe's a annoncé en septembre 2026 un partenariat de livraison par drone avec Wing et DoorDash. | 2026-09-24 | 2026 ; fin NaN | NaN | Très frais | citeturn6search3 |
| YUM | Restaurant Supply Chain Solutions | Yum identifie RSCS comme organisation de supply-chain dédiée/exclusive servant son système de restaurants/franchisés. | Publication NaN ; page actuelle reçue 2026-10-15 | NaN | NaN | Présent sur source actuelle ; conserver `publication_date=NaN`, ne pas antidater | citeturn6search14 |
| CL | WHO Foundation | Colgate-Palmolive et la WHO Foundation ont annoncé une collaboration pluriannuelle de quatre ans. | 2026-01-20 | Durée publiée : 4 ans ; dates exactes NaN | 4 ans | Frais / durée explicite | citeturn7search6 |
| COST, C | Citigroup ; Visa | Costco présente actuellement la Costco Anywhere Visa Card by Citi : Citi est l'émetteur, Visa le réseau. | Page actuelle ; publication NaN | Actif à réception ; fin NaN | NaN | Actif d'après documentation actuelle | citeturn9search0turn9search3turn9search6 |
| GIS | Nestlé | General Mills identifie **Cereal Partners Worldwide** comme coentreprise avec Nestlé pour les céréales hors Amérique du Nord. | Page actuelle ; publication NaN | JV active sur page actuelle ; fin NaN | NaN pour part de capital dans la source exploitée | Actif à réception | citeturn7search13 |
| GIS | Nestlé + Häagen-Dazs Japan JV | General Mills a publié $58 M d'after-tax earnings FY2025 provenant **au total** de ses JVs CPW et Häagen-Dazs Japan. | FY2025 | FY2025 | **$58 M**, dénominateur = résultat après impôt combiné des deux JVs, pas CPW seul | Exploitable comme poids combiné ; ne pas affecter $58 M à Nestlé seul | citeturn7search16 |
| HSY | Earthworm Foundation ; Airbus/Starling | Hershey documente l'utilisation d'Earthworm Foundation et de la technologie satellite Starling d'Airbus dans sa chaîne cacao/déforestation. | Page officielle actuelle | NaN | NaN | Exposition/partenariat actuel documenté | citeturn7search2 |
| HSY | Chaîne cacao Côte d'Ivoire/Ghana | Hershey indiquait que son système CLMRS couvrait 95 % de ses volumes de cacao en Côte d'Ivoire et au Ghana en 2024. | 2024 | FY2024 | **95 %**, dénominateur = volumes de cacao Hershey dans les deux pays visés | Poids historique ; ne pas prolonger le 95 % sans nouvelle mesure | citeturn7search29 |
| MDLZ | AB InBev, Coca-Cola, Colgate-Palmolive, Danone, Unilever | Mondelez a participé au programme 100+ Accelerator avec ces groupes, fournissant une relation de partenariat d'innovation explicitement nommée. | 2025-05/06 | Programme 2025 ; fin NaN | NaN | Frais comme fait de partenariat ; pas un arc fournisseur-client | citeturn8search19 |
| MO | JT Group / Japan Tobacco | La JV Horizon entre Altria et JT Group porte sur la commercialisation américaine de produits de tabac chauffé ; en août 2025 Horizon a déposé des demandes réglementaires liées à Ploom et aux sticks Marlboro. | JV initiale 2022 ; actualisation 2025-08 | NaN ; JV décrite initialement comme de durée perpétuelle | Majorité Altria ; % exact non récupéré dans la source exploitée | Relation rafraîchie en 2025 | citeturn8search2turn8search5 |
| PG | Réseau fournisseurs externe anonyme | P&G indique travailler avec **plus de 50 000 external business partners** couvrant matières, emballages, équipements, transport, fabrication contractuelle, logistique et IT. | 2026-01-26 | Actuel | **>50 000 partenaires** ; dénominateur = external business partners | Exposition supply-chain vérifiée, mais **pas d'arc individuel** tant qu'une contrepartie n'est pas nommée | citeturn10search8 |
| TGT | Ulta Beauty | Target et Ulta ont annoncé qu'ils ne renouvelleraient pas leur partenariat Ulta Beauty at Target après août 2026. | 2025-08-14 | Fin économique annoncée : **août 2026** | NaN | **Terminé** au 15/10/2026 ; excellent label négatif/fin d'arc | citeturn10search1 |
| TGT | CVS Health | Target documente le transfert historique de ses pharmacies à CVS, qui opère les pharmacies CVS Pharmacy à l'intérieur de magasins Target. | Page actuelle | Relation en cours sur page actuelle ; début issu de l'opération 2015 | NaN | Relation opérationnelle actuelle documentée | citeturn10search2turn10search6 |
| COP | QatarEnergy | ConocoPhillips documente sa participation avec QatarEnergy dans les projets LNG qataris/North Field. | Page officielle actuelle | NaN | Pourcentages non retenus ici faute de validation HTML indépendante dans cette passe | Actif à réception ; poids = NaN | citeturn11search0turn11search16 |
| WMB | Chevron | Williams a indiqué avoir mis en service en août 2024 des installations recevant la production du champ offshore Anchor de Chevron. | 2024-11-06 | Mise en service août 2024 ; fin NaN | NaN | **Historique vérifié seulement** ; ne pas prolonger automatiquement à octobre 2026 | citeturn11search1 |
| XOM | Hess ; CNOOC | ExxonMobil Guyana publie la structure du Stabroek Block : ExxonMobil Guyana opérateur 45 %, Hess 30 %, CNOOC 25 %. | 2025-09-22 | Actif à la publication ; fin NaN | **45 % / 30 % / 25 %**, dénominateur = intérêts du Stabroek Block | Frais et fortement exploitable | citeturn11search2turn11search14 |
| AXP | Delta Air Lines | American Express documente ses cartes co-brandées Delta SkyMiles et leurs avantages associés. | Page actuelle | Actif à réception ; fin NaN | NaN | Arc commercial actuel | citeturn12search0turn12search3turn12search6 |
| BAC | Visa | Bank of America distribue des cartes de crédit opérant sur le réseau Visa. | Page actuelle | Actif à réception ; fin NaN | NaN | Relation réseau de paiement documentée ; ne pas confondre avec une dépendance exclusive | citeturn12search1 |
| COF | Discover Financial Services | Capital One a **finalisé** l'acquisition de Discover. | 2025-05-18 | Closing : 2025-05-18 | Montant non retenu ici | **Terminé/clos** : transformation d'identité et consolidation, pas partenariat actif autonome | citeturn13search0turn13search3 |
| GS | Apple / Apple Card | Goldman Sachs a conclu un accord pour la transition du programme Apple Card vers un autre émetteur. | 2026-01-07 / information FY2025 | Transition engagée ; fin exacte NaN | Coûts de terminaison mentionnés mais valeur non retenue ici | **Relation en extinction** | citeturn13search1turn13search28 |
| JPM | Apple | Chase a été annoncé comme futur émetteur de l'Apple Card ; la transition était annoncée sur environ 24 mois. | 2026-01-07 | Transition ~24 mois ; fin exacte NaN | Durée indicative ≈24 mois | **Annoncé / transition en cours**, ne pas coder actif historique avant le début réel des comptes migrés | citeturn13search2 |
| AMGN | Generate Biomedicines | Amgen et Generate ont signé une collaboration multi-cibles ; Amgen annonçait $50 M initiaux, jusqu'à $1,9 Md de valeur potentielle pour les cinq premiers programmes, plus milestones/royalties. | 2022-01-06 | NaN | **$50 M upfront ; jusqu'à $1,9 Md potentiel** ; royalties jusqu'à low-double-digits selon programme | **Historique vérifié uniquement** ; aucune prolongation 2026 sans refresh | [Amgen — communiqué officiel](https://www.amgen.com/newsroom/press-releases/2022/01/amgen-and-generate-biomedicines-announce-multitarget-multimodality-research-collaboration-agreement) citeturn14search21 |
| BIIB | City Therapeutics | Biogen et City Therapeutics ont annoncé une collaboration stratégique de recherche sur des thérapies RNAi. | 2025-05-27 | NaN | NaN | Frais | [Biogen — communiqué officiel](https://investors.biogen.com/news-releases/news-release-details/biogen-and-city-therapeutics-announce-strategic-research) citeturn14search2 |
| CI | Headspace | Cigna Healthcare et Headspace ont annoncé une offre commune ; les sociétés doivent notamment développer du contenu personnalisé pour les clients Cigna. | 2025-11-10 | NaN | NaN | Frais | [Cigna — communiqué officiel](https://newsroom.cigna.com/2025-11-10-Headspace-for-Cigna-Healthcare-Enhances-Everyday-Mental-Health-Support-Through-Self-Guided%2C-Science-Backed-Resources) citeturn15search32 |
| CVS | Google Cloud | CVS Health et Google Cloud ont annoncé un partenariat stratégique ; la filiale Health100 doit lancer une plateforme d'engagement santé AI-native utilisant les technologies Google Cloud. | 2026-03-05 | 2026 ; fin NaN | NaN | Frais | [CVS Health — source officielle](https://www.cvshealth.com/news/company-news/cvs-health-and-google-cloud-announce-new-strategic-partnership.html) citeturn15search1 |
| DHR | AstraZeneca | Danaher a annoncé un partenariat avec AstraZeneca pour le développement et la commercialisation de diagnostics de précision, incluant des diagnostics alimentés par l'IA. | 2025-05-29 | NaN | NaN | Frais | [Danaher — source officielle](https://investors.danaher.com/2025-05-29-Danaher-Announces-Diagnostic-Development-and-Commercialization-Partnership-to-Scale-Precision-Medicine) citeturn15search2 |
| DHR | NVIDIA | Danaher a annoncé le 14 octobre 2026 une collaboration associant les technologies IA NVIDIA aux instruments, workflows et données scientifiques Danaher. | **2026-10-14** | NaN | NaN | **Très frais : J-1 de réception** | citeturn15search26turn15search34 |
| ELV | National Association of Community Health Centers | Elevance Health et NACHC ont annoncé une collaboration autour de modèles « food as medicine » intégrés aux soins primaires. | 2025-08-18 | NaN | NaN | Frais | [Elevance — source officielle](https://www.elevancehealth.com/newsroom/elevance-health-national-association-of-community-health-centers-partnership-integrates-food-as-medicine-with-primary-care) citeturn15search3 |
| GILD | PAHO | La page actuelle de Gilead met en avant un partenariat avec la Pan American Health Organization pour accélérer l'accès au lenacapavir semestriel en prévention du VIH en Amérique latine et dans les Caraïbes. | Publication exacte NaN | NaN | NaN | Visible sur source actuelle ; conserver publication `NaN`, réception 2026-10-15 | [Gilead — site officiel](https://www.gilead.com/) citeturn19search0 |
| HUM | Vori Health ; HOPCo ; TailorCare | Humana a annoncé des accords de value-based care musculosquelettique avec Vori Health et HOPCo, en plus de TailorCare ; certains déploiements TailorCare étaient programmés pour novembre 2025 et janvier 2026. | 2025-08-27 | Déploiements 2025–2026 ; fin NaN | NaN | Frais | [Humana — source officielle](https://policy.humana.com/news-and-resources/news-press/2025/humana-announces-new-agreements-to-expand-specialized-care) citeturn16search1 |
| HUM | Epic | Humana a intégré certaines informations de couverture dans MyChart via une collaboration avec Epic. | 2025-07-15 | 2025 ; fin NaN | NaN | Frais | [Humana — source officielle](https://policy.humana.com/news-and-resources/news-press/2025/humana-simplifies-access-to-coverage-and-care) citeturn16search25 |
| ISRG | Deion Sanders | Intuitive a annoncé une collaboration de sensibilisation des patients aux options chirurgicales, notamment la chirurgie assistée par robot. | 2026-07-27 09:15 EDT | 2026 ; fin NaN | NaN | Frais, mais **marketing/éducation**, pas fournisseur-client | [Intuitive — source officielle](https://isrg.intuitive.com/news-releases/news-release-details/intuitive-collaborates-deion-coach-prime-sanders-raise-patient/) citeturn16search18 |
| LLY | NVIDIA | Lilly et NVIDIA ont annoncé un laboratoire de co-innovation IA appliqué à la découverte et au développement de médicaments. | 2026-01-12 | NaN | NaN | Frais | [Lilly — source officielle](https://investor.lilly.com/news-releases/news-release-details/nvidia-and-lilly-announce-co-innovation-ai-lab-reinvent-drug) citeturn17search4 |
| MDT | Philips | Medtronic et Philips ont renouvelé une collaboration de plus de 30 ans par un nouvel accord pluriannuel sur le monitoring patient. | 2025-07-02 | Accord multi-year ; fin exacte NaN | Historique relationnel >30 ans, durée du nouvel accord non chiffrée | Frais | [Medtronic — source officielle](https://news.medtronic.com/Medtronic-announces-strategic-partnership-with-Philips-to-expand-access-to-patient-monitoring-technology) citeturn17search1 |
| MDT | GE HealthCare | Medtronic a renouvelé et élargi en 2026 son alliance stratégique globale avec GE HealthCare dans les solutions de soins/monitoring. | 2026-03-03 | Pluriannuel ; fin exacte NaN | NaN | Frais | [Medtronic — source officielle](https://news.medtronic.com/Medtronic-expands-multiyear-global-strategic-alliance-with-GE-HealthCare-designed-to-accelerate-next-generation-technology-innovation%2C-increase-access-to-integrated-clinical-solutions%2C-and-strengthen-collaboration) citeturn17search29 |
| SYK | CMR Surgical | Stryker et CMR Surgical ont annoncé en octobre 2026 une alliance stratégique autour du système robotique Versius, combinant technologie CMR et portée commerciale Stryker. | **2026-10-12** | NaN | NaN | Très frais | [Stryker — newsroom officiel](https://www.stryker.com/us/en/about/news/index.html) citeturn17search11turn17search19 |
| TMO | Sanofi | Thermo Fisher et Sanofi ont étendu leur partenariat ; Thermo Fisher doit acquérir le site de production stérile Sanofi de Ridgefield et continuer d'y produire des médicaments pour Sanofi. | 2025-07-16 | Closing/transition selon transaction ; fin de manufacturing NaN | Conditions financières non publiées | Frais | [Thermo Fisher — source officielle](https://ir.thermofisher.com/investors/news-events/news/news-details/2025/Thermo-Fisher-Scientific-and-Sanofi-Expand-Strategic-Partnership-to-Enable-Additional-U-S--Drug-Product-Manufacturing/default.aspx) citeturn18search1 |
| TMO | NVIDIA | Thermo Fisher a annoncé une collaboration stratégique avec NVIDIA pour des solutions IA et l'automatisation des laboratoires. | 2026-01-12 | NaN | NaN | Frais | [Thermo Fisher — source officielle](https://ir.thermofisher.com/investors/news-events/news/news-details/2026/Thermo-Fisher-Scientific-Announces-Strategic-Collaboration-With-NVIDIA-Leveraging-AI-to-Advance-Scientific-Instrumentation-and-Accelerate-Laboratory-Performance/default.aspx) citeturn18search7 |
| UNH | Goodwill | UnitedHealth Group documente une collaboration avec Goodwill visant à développer et former des professionnels de santé et améliorer l'accès aux soins. | 2025-09-23 | NaN | NaN | Frais | [UnitedHealth Group — source officielle](https://www.unitedhealthgroup.com/newsroom/posts/2025/2025-09-23-uhg-goodwill-partnering-to-develop-health-care-workforce.html) citeturn18search2 |
| UNH | Fairview Health Services | UHG documente un partenariat avec Fairview autour de modèles de gestion des maladies chroniques. | 2025-07-22 | NaN | Le programme Fairview est décrit comme l'un de six collaboratifs communautaires ; pas de % financier | Frais | citeturn18search5 |
| ETN | Satair | Eaton a publié l'extension à long terme de son accord de distribution mondiale exclusive avec Satair pour certains composants de carburant commerciaux. | 2025-10-15 | Long terme ; fin exacte NaN | Exclusivité sur périmètre produit publié ; montant NaN | Frais | [Eaton — archive officielle 2025](https://www.eaton.com/us/en-us/company/news-insights/news-releases/2025.html) citeturn20search13 |
| GD | Firehawk Aerospace | General Dynamics Ordnance and Tactical Systems indique avoir signé un teaming agreement avec Firehawk pour accélérer le développement/production de moteurs base-bleed 155 mm. | Date exacte NaN dans l'extraction | NaN | Produit : moteurs 155 mm ; montant NaN | Présent dans l'archive officielle actuelle ; publication exacte à conserver NaN tant qu'elle n'est pas réextraite | [GD-OTS — archive officielle](https://www.gdots.com/news/pressrelease/) citeturn20search1 |
| HON | U.S. Department of War | Honeywell Aerospace a annoncé un accord incluant **$500 M** d'investissements pluriannuels de capacité de production. | 2026-03-25 | Multi-années ; fin NaN | **$500 M**, dénominateur = engagement de capacité décrit dans l'accord | Frais | [Honeywell — source officielle](https://investor.honeywell.com/news-releases/news-release-details/honeywell-aerospace-department-war-sign-groundbreaking-agreement) citeturn20search29 |
| NOC | U.S. Department of War ; Lockheed Martin | Northrop Grumman a annoncé deux accords-cadres pluriannuels totalisant plus de $3 Md pour augmenter la production et accélérer les livraisons de technologies de munitions/défense. | 2026-08-03 | Pluriannuel ; fin NaN | **>$3 Md au total**, dénominateur = deux framework agreements | Très frais | citeturn20search6 |
| PH | Filtration Group Corporation | Parker-Hannifin annonce avoir achevé l'acquisition de Filtration Group Corporation. | 2026-08-06 | Closing au plus tard 2026-08-06 | Prix NaN dans l'extrait exploité | **Acquisition close** : intégrer comme événement de structure/filiale, pas comme partenariat persistant | [Parker — archive officielle](https://investors.parker.com/news-events/press-releases) citeturn20search30 |
| APD | Fabricant de semi-conducteurs non nommé à Taïwan | Air Products a annoncé un accord de long terme pour fournir des gaz industriels de haute pureté à plusieurs nouvelles fabs et installations de packaging. | 2026-07-21 | Long terme ; fin NaN | Plusieurs fabs + back-end facilities ; volumes NaN | Frais ; **contrepartie = anonyme**, ne pas tenter de l'identifier par déduction | [Air Products — newsroom](https://www.airproducts.com/company/news-center) citeturn21search0turn21search20 |
| SHW | Industries clientes, non contreparties individuelles | Sherwin-Williams documente des expositions industrielles à l'aéronautique, automobile, électronique, énergie, équipements lourds, militaire, rail, oil & gas, power generation, etc. | Page actuelle | Actuel | Pas de part de CA publiée dans la page utilisée | **Exposition sectorielle seulement**, pas d'arcs individuels | [Sherwin-Williams — site officiel](https://www.sherwin-williams.com/) citeturn21search1 |
| AMT | NPower | American Tower fait apparaître dans son Media Hub un partenariat avec NPower consacré à l'accès à la technologie et à la littératie numérique. | Date exacte NaN | NaN | NaN | Partenariat nommé, mais nature sociale plutôt que supply-chain ; feature séparée recommandée | [American Tower — Media Hub](https://www.americantower.com/media-hub) citeturn21search10 |
| PSA | Base clients / actifs | Public Storage indique actuellement plus de 4 500 installations aux États-Unis servant bien plus de deux millions de clients. | Page actuelle | Actuel | **>4 500 facilities ; >2 M customers** | Exposition opérationnelle actuelle ; clients anonymes, donc aucun arc client individuel | [Public Storage — IR](https://investors.publicstorage.com/investor-relations/default.aspx) citeturn21search30 |
| SPG | Portefeuille de centres commerciaux | Au 31/03/2026, Simon publiait 96,0 % d'occupation, $61,99 de base minimum rent/sq.ft et $819 de retailer sales/sq.ft sur douze mois. | 2026-05-11 | Mesure au 2026-03-31 | **96,0 % occupancy ; $61,99/sq.ft rent ; $819/sq.ft retailer sales TTM** | Exposition locative fraîche ; ne crée pas de locataire nommé | [Simon — source officielle](https://investors.simon.com/news-releases/news-release-details/simonr-reports-first-quarter-2026-results-increases-full-year/) citeturn21search3 |

Plusieurs de ces relations enrichissent aussi les **44 tickers déjà documentés** : NVIDIA réapparaît avec CSCO, DHR, LLY et TMO ; Google/Alphabet avec HD et CVS ; Lockheed Martin avec NOC ; AMD/INTC/QCOM avec HPQ. Ces relations doivent être stockées **une seule fois par arc économique** et non dupliquées parce que les deux extrémités appartiennent à l'univers.

## Fins de relations, fraîcheur et états temporels

Cette passe confirme que ton problème principal n'est pas seulement de trouver des relations, mais de **ne pas fabriquer leur persistance**. L'exemple Target–Ulta est particulièrement utile : l'accord était encore documentable en 2025, mais la publication disait explicitement qu'il prendrait fin en août 2026. Un modèle qui appliquerait uniquement une durée fixe à partir du dernier document risquerait de conserver à tort l'arc après sa vraie date de fin. citeturn10search1

Même logique pour Goldman Sachs/Apple et JPMorgan/Apple : il faut représenter une **transition**, pas simplement supprimer `GS→Apple` le 7 janvier 2026 et créer `JPM→Apple` comme pleinement actif le même jour. Chase a annoncé une transition d'environ 24 mois, tandis que Goldman a déclaré le programme en voie de transfert/terminaison. citeturn13search1turn13search2turn13search28

| Relation / événement | Dernière preuve utile | Information temporelle explicite | Valeur conseillée au 15/10/2026 |
|---|---|---|---|
| TGT ↔ Ulta | 2025-08-14 | Fin annoncée en août 2026 | `terminated` ; `economic_end=2026-08` citeturn10search1 |
| GS ↔ Apple Card | 2026-01-07 / FY2025 | Transition hors de Goldman | `terminating` ; fin exacte `NaN` citeturn13search1turn13search28 |
| JPM ↔ Apple Card | 2026-01-07 | Migration attendue sur ~24 mois | `announced_transition` ; ne pas coder tout le portefeuille comme migré citeturn13search2 |
| COF ← Discover | 2025-05-18 | Acquisition close | `completed_acquisition`; le nœud Discover historique doit être conservé pour les dates antérieures citeturn13search0turn13search3 |
| PH ← Filtration Group | 2026-08-06 | Acquisition terminée | `completed_acquisition`; modifier la hiérarchie de propriété à partir du closing citeturn20search30 |
| MRVL ↔ AWS | 2024-12-02 | Collaboration **5 ans** | La durée publiée doit primer sur l'expiration fallback ; date exacte de fin `NaN` si le début contractuel exact n'est pas donné citeturn3search27 |
| BKNG ↔ Etraveli | 2025-06-12 | Extension **8 ans**, relation depuis 2019 | `active_by_explicit_term`; ne pas calculer une fin exacte sans point de départ contractuel formel citeturn4search0 |
| MDT ↔ Philips | 2025-07-02 | Nouvel accord « multi-year », relation >30 ans | `active_by_explicit_multiyear`; fin `NaN` citeturn17search1 |
| WMB ↔ Chevron/Anchor | 2024-11-06 | Mise en service en août 2024 mais aucune fin récupérée | `historical_verified`; actif au 15/10/2026 = `NaN`, pas `1` citeturn11search1 |
| MCHP ↔ TSMC/JASM | 2024-04-08 | Capacité/fabrication annoncée, fin non publiée | `historical_verified`; actif fin pilote = `NaN` sans nouvelle confirmation citeturn2search3 |
| AMGN ↔ Generate | 2022-01-06 | Collaboration et milestones, mais pas de refresh récupéré | `historical_verified`; actif 2026 = `NaN` citeturn14search21 |

Pour ton dataset, je conserverais donc **deux variables distinctes** plutôt qu'un unique `active`: `announced_status` issu du document et `model_observation_status` issu de ta logique de censure. Par exemple, `announced_status="partnership"` peut coexister avec `model_observation_status="expired_unconfirmed"`. Cela évite de transformer l'absence de nouvelle publication en fausse résiliation.

## Expositions et poids économiques directement exploitables

Les poids ci-dessous sont les plus intéressants pour créer des features continues. Ils doivent conserver le **dénominateur exact**, car mélanger « % de participation », « % de volume », « part d'occupation » et « montant d'un contrat » détruirait l'interprétation économique.

| Ticker | Variable brute | Valeur | Unité | Dénominateur / périmètre | Date économique | Source |
|---|---|---:|---|---|---|---|
| XOM | Participation opérateur Guyana/Stabroek | 45 | % | Intérêt dans le Stabroek Block | 2025-09-22 | ExxonMobil ; Hess 30 %, CNOOC 25 % citeturn11search2 |
| XOM | Participation Hess Guyana/Stabroek | 30 | % | Même bloc | 2025-09-22 | citeturn11search2 |
| XOM | Participation CNOOC Guyana/Stabroek | 25 | % | Même bloc | 2025-09-22 | citeturn11search2 |
| HSY | Couverture CLMRS | 95 | % | Volumes de cacao Hershey en Côte d'Ivoire + Ghana | 2024 | Historique seulement citeturn7search29 |
| GIS | Résultat JVs | 58 | USD millions | After-tax earnings FY2025 **CPW + Häagen-Dazs Japan combinés** | FY2025 | Ne pas attribuer 58 M à Nestlé seul citeturn7search16 |
| TXN | Aide CHIPS maximale annoncée | 1.6 | USD milliards | Plafond de l'award fédéral | 2024-12-20 | Pas égal à cash reçu citeturn3search3 |
| TXN | Investissements de fabrication annoncés | >60 | USD milliards | Sept fabs américaines | Plan publié 2025 | Capex annoncé, pas dépenses déjà réalisées citeturn3search6 |
| NOC | Valeur de deux framework agreements | >3 | USD milliards | Deux accords pluriannuels | 2026-08-03 | citeturn20search6 |
| HON | Engagement de capacité de production | 500 | USD millions | Accord Honeywell Aerospace / Department of War | 2026-03-25 | citeturn20search29 |
| AMGN | Paiement initial Generate | 50 | USD millions | Collaboration initiale | 2022-01-06 | Historique citeturn14search21 |
| AMGN | Valeur potentielle annoncée | jusqu'à 1.9 | USD milliards | Cinq programmes initiaux, sous conditions | 2022-01-06 | **Potentiel**, pas revenu certain citeturn14search21 |
| PG | Partenaires externes | >50 000 | nombre | External business partners | 2026-01-26 | Anonymes ; exposition réseau uniquement citeturn10search8 |
| HD | Magasins concernés par plateformes de livraison | >2 000 | magasins | Offre Uber Eats/DoorDash/Instacart annoncée | 2025-01-22 | Publication seule expirée selon règle 550 jours citeturn5search0 |
| BKNG | Durée extension Etraveli | 8 | années | Partenariat commercial | 2025-06-12 | Date de fin exacte `NaN` citeturn4search0 |
| MRVL | Durée collaboration AWS | 5 | années | Collaboration stratégique | 2024-12-02 | Date de fin exacte `NaN` citeturn3search27 |
| ABT | CA FY2025 | 44.3 | USD milliards | Abbott total | FY2025 | Résultats publiés le 23/01/2026 citeturn14search0 |
| ABT | CA Q4 dispositifs médicaux | 5.4 | USD milliards | Segment Medical Devices | Q4 2025 | citeturn14search16 |
| ABT | Croissance organique Q4 Diabetes Care | 16.2 | % | Diabetes Care | Q3 2025 dans la publication citée | Conserver période exacte de la publication, ne pas mélanger avec FY2025 citeturn14search16 |
| PSA | Installations | >4 500 | facilities | États-Unis | Page reçue 2026-10-15 | citeturn21search30 |
| PSA | Clients | >2 000 000 | clients | Portefeuille Public Storage U.S. | Page reçue 2026-10-15 | Clients anonymes citeturn21search30 |
| SPG | Occupancy | 96.0 | % | U.S. malls + Premium Outlets, selon tableau publié | 2026-03-31 | citeturn21search3 |
| SPG | Base minimum rent | 61.99 | USD / sq.ft | Même portefeuille | 2026-03-31 | citeturn21search3 |
| SPG | Retailer sales | 819 | USD / sq.ft | Trailing 12 months au 31/03/2026 | 2026-03-31 | citeturn21search3 |
| TMO | CA annuel approximatif actuel | >40 | USD milliards | Thermo Fisher total | Page mise à jour juillet 2026 | Valeur présentée comme annual revenue « over $40 billion » citeturn18search19 |
| UNH | Population servie | 148 | millions de personnes | UnitedHealth Group / UnitedHealthcare + Optum selon page corporate | Page actuelle | Exposition d'échelle, pas nombre de clients contractuels nommés citeturn18search8 |

Les valeurs de type « jusqu'à $1,9 Md », « >$3 Md » ou « >50 000 » devraient conserver une colonne d'opérateur, par exemple `value_operator ∈ {=, >, >=, <, <=, up_to}`, et non être converties silencieusement en valeurs exactes. C'est particulièrement important pour les milestones pharmaceutiques : un potentiel contractuel n'est ni une créance ni un revenu réalisé. citeturn14search21

## Candidats non intégrés et lacunes restantes

Plusieurs recherches ont donné des pistes très plausibles mais seulement à travers une source secondaire dans cette passe. Conformément à ta règle, **je ne les transforme pas en faits intégrés**. Elles doivent rester dans une table `candidate_edges`, pas dans `verified_edges`.

| Ticker | Piste candidate | Ce que la piste indique | Pourquoi je ne l'intègre pas encore |
|---|---|---|---|
| PNC | Coinbase | Partenariat annoncé en juillet 2025 pour intégrer des services crypto et fournir certains services bancaires à Coinbase. | La preuve récupérée ici est Reuters ; source primaire PNC/Coinbase non récupérée dans cette passe. citeturn22news41 |
| NEE | Google Cloud ; Meta ; WPPI Energy | Reuters rapporte en décembre 2025 des projets data centers avec Google Cloud, >2,5 GW de contrats propres avec Meta et 168 MW Point Beach avec WPPI. | Très intéressant économiquement, mais **à valider sur communiqué/8-K officiel avant ingestion**. citeturn22news39 |
| SRE | KKR ; CPP Investments ; ADIA | Reuters rapporte la vente de 45 % de Sempra Infrastructure Partners pour $10 Md ; après closing consortium 65 %, Sempra 25 %, ADIA 10 %. | Excellente piste identité/capital, mais source primaire non récupérée ici. citeturn22news40 |
| AEP | Transource, Dominion Energy, FirstEnergy | Reuters rapporte environ $1,7 Md de projets de réseau, dont $1,1 Md via Transource/JV et $600 M côté AEP. | Ne pas intégrer tant que PJM/AEP/Transource n'est pas récupéré directement. citeturn22news42 |
| NUE | The Nuclear Company | Une source secondaire rapporte un partenariat autour d'acier certifié pour la chaîne nucléaire américaine. | Source officielle non récupérée ; reste candidate. citeturn21news34 |

Après les ajouts ci-dessus, **46 des 98 tickers prioritaires restent sans nouveau fait économique suffisamment vérifié dans cette passe**. Ils ne doivent surtout pas recevoir `0`; leur état demeure `NaN / not_verified_in_this_pass`.

| Groupe | Tickers encore à traiter |
|---|---|
| Technologie | **ADI, MSTR** |
| Consommation cyclique | **F, GME, MAR, ROST, SBUX, TJX** |
| Consommation défensive | **KMB, PEP** |
| Énergie | Aucun des trois n'est totalement vide après cette passe, mais **WMB n'a toujours qu'une preuve historique non rafraîchie** |
| Finance | **BLK, MCO, MS, PNC, SCHW, SPGI, STT, USB, WFC** |
| Santé | **BSX, JNJ, MRK** |
| Industrie | **CAT, CSX, DE, EMR, FDX, MMM, NSC, UNP, UPS, WM** |
| Matériaux | **FCX, NEM, NUE, STLD** |
| Immobilier | **DLR, O, PLD** |
| Utilities | **AEP, D, DUK, EXC, NEE, SO, SRE** |

Le bloc **utilities** reste clairement le point faible de cette passe : des pistes existent pour AEP, NEE et SRE, mais je n'ai pas obtenu à temps les publications primaires correspondantes et je préfère donc les laisser candidates plutôt que polluer le graphe avec une validation secondaire. citeturn22news39turn22news40turn22news42

Même prudence sur les identités historiques : l'ancrage SEC actuel améliore fortement la normalisation, mais le chantier « émetteur/CIK/LEI/ISIN/classes d'actions/fusions-cissions **point-in-time** pour les 142 » n'est **pas terminé**. Le bon schéma n'est pas de remplacer une identité par la plus récente, mais de conserver des intervalles du type `entity_id`, `security_id`, `valid_from`, `valid_to`, `announcement_date`, `effective_date`, `source_received_at`. Le mapping courant SEC peut initialiser le dernier intervalle, jamais les intervalles antérieurs. citeturn0view0turn1view0

Enfin, cette recherche fournit plusieurs exemples montrant pourquoi tes nœuds « société » et « titre coté » doivent rester séparés : une acquisition close comme **Capital One–Discover** modifie la structure économique à une date de closing déterminée, alors qu'un changement de carte ou une transition comme **Goldman/Chase–Apple Card** modifie un contrat sans fusionner les entreprises. citeturn13search0turn13search1turn13search2 Cette séparation sera déterminante pour éviter à la fois le double comptage, le look-ahead bias et les faux arcs persistants dans les features de graphe.