# Compléter les features PFE du pilote hourly

Inventaire du 16 octobre 2026. Même année figée :
`[2025-10-14T00:00:00Z, 2026-10-14T00:00:00Z)`.
Les anciens jeux et la collecte options active restent inchangés.

## Inventaire avant implémentation

| Bloc | Faisable immédiatement | Après collecte / limite |
| --- | --- | --- |
| Macro | Moyennes, écarts-types, pentes, révisions chiffrées et spreads de taux sur ALFRED local | Calendrier d'annonces et consensus historique : publications qualifiées nécessaires |
| Références | Compléments niveaux/rendements/risques sur ETF/VIX locaux | FX et énergie FRED/ALFRED accessibles ; ni taux H.10 ni spot énergie ne deviennent des contrats tradables |
| Graphes | Centralités dirigées, deux sauts, canaux voisins, paires, changements documentaires et attributs séparés | Poids confidentiels et chronologie historique certifiée restent inconnus |
| Qualité daily | Normalisation et qualité des OHLCV daily locaux | Prix/volumes ajustés et complétude de séance non certifiés |
| Politique | Moteur PFE disponible | Histoire partis/majorités à sourcer ; cycle électoral déjà calculé |
| COT | Collecteur et features PFE disponibles | Capture publique ciblée possible ; publication hebdomadaire historique exacte non déduite du mardi économique |
| International | Collecteur et features PFE disponibles | Captures officielles ciblées possibles ; valeurs latest-only indisponibles rétrospectivement en strict |
| UCDP | Import et agrégats PFE disponibles | CSV publics accessibles sans token API ; millésimes, publication et trous de couverture à conserver |
| Fondamentaux SEC | Collecteur et features PFE disponibles | `SEC_USER_AGENT` avec vrai contact absent au contrôle ; demandé à l'utilisateur |
| Intrabar / séance fine | Moteur PFE disponible | H1 insuffisant ; collecte minute volumineuse et quotas d'exports déjà utilisés par les options |
| Options enrichies | Prix/volume et transformations déjà en production | IV/Greeks/OI/bid-ask absents des archives H1 ; pas de reconstruction fictive |
| Corporate actions | Collecteur PFE disponible | Schéma fournisseur et convention d'ajustement des prix à qualifier avant total return |
| Finances textuelles / news | Import/extraction PFE disponibles | Corpus annuel autorisé et extraction revue manquants ; FNSPID ancien ne couvre pas cette année |
| GDELT | Capture récente possible | Fenêtre DOC courte, pas un historique annuel complet ; détection ≠ publication ni événement vérifié |
| Consensus professionnel | Import PFE disponible | Export/licence et historiques qualifiés non fournis |

Les neuf colonnes Hurst/FFT incompatibles avec une fenêtre de cinq ne sont
pas réparées en changeant silencieusement leur définition. Les douze anciens
trous calendrier ont déjà des équivalents dans le sidecar XNYS.

## Contrat de réalisation

Nouveaux sidecars et captures versionnés, reprise par empreinte, budgets réseau
bornés, aucun remplacement des sorties existantes. NaN et masques conservés.
Les captures réellement reçues maintenant ne deviennent pas des informations
disponibles à l'époque. `publication_proxy`, lorsqu'il existe, reste explicitement
exploratoire et séparé du strict. Aucune sélection de features ni benchmark.

L'état final et les commandes seront documentés dans `docs/src/pfe/us-pfe-completion.md`.

Les OHLCV des contreparties extérieures ne faisaient pas partie du premier lot
de 142 titres. L'[extension internationale](graph/us-counterparty-features.md) les
prépare séparément ; sociétés sans série propre conservées comme nœuds, sans
prix fictif ni substitution par une maison mère.

## Réalisation du 16 octobre 2026

[Inventaire après implémentation, sorties et limites](../../src/pfe/us-pfe-completion.md).
Les blocs locaux, macro/références publiques, état politique et compléments
GNN sont produits. Le contact SEC a depuis été fourni : 141 émetteurs
capturés et millésimes préparés, 142 sidecars hourly de 188 colonnes produits. Le REST minute
a été qualifié et lancé pour les 142 titres, avec budget persistant de
6 Gio, sans utiliser les exports bulk des options. Les corporate actions
ont été capturées sur 142 tickers ; 23 dividendes sans devise restent en
quarantaine. COT/TSMC/UCDP ont des calculs à réception mais ne sont pas
présentés comme observations connues sur toute l'année historique.

Le [premier lot news primaire et extraction PFE hors modèle local](../../src/pfe/news/us-pfe-news.md)
est maintenant produit : 40 articles HTML et quatre titres FDA, associés à
45/142 actions ; 47 faits, 43 événements distincts. Couverture annuelle encore
incomplète, pas de nouveau benchmark FinBERT ni d'antidatage des faits collectés.

L'[intégration du rapport news](../../src/pfe/news/us-pfe-news-research-database.md) ajoute
depuis 91 articles et 106 faits revus : base fusionnée de 135 articles et
153 faits, associations vérifiées sur 78/142 tickers. Les 7 060 propositions
IA restent isolées dans les tables de revue ; ni couverture complète ni
certification historique revendiquées. Modèles et sidecars hourly non modifiés.
