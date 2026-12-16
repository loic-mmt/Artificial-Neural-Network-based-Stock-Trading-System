# Contreparties internationales et sociétés sans cotation propre

Périmètre : entreprises nommées du graphe US, même année pilote
`[2025-10-14, 2026-10-14)`. Production séparée des 142 actifs tradés.

| Étape | Contrat |
| --- | --- |
| Inventaire | Entreprises légales, holding/filiale, cotation/ADR, devise, fuseau, horaires ; inconnus explicites |
| Prix | LSE en priorité ; complément public séparé et borné ; aucun contournement des refus ; IPO/radiations respectées |
| Taille | Observations réelles et estimation avant calcul |
| Features | PFE épinglé, fenêtres 5/20/60, année cible et chauffe antérieure ; aucune minute inventée |
| Relations | Delta sourcé, horloges conservées, mesures distinctes des poids ; non cotées sans OHLCV fictif |
| GNN temporel | Dernière clôture disponible, âge borné, masques ; aucun prix de parent affecté à la filiale |
| Audit | Empreintes, clés, devises, préfixes, IPO/radiations, anciens scripts inchangés |

[Réalisation, commandes et limites](../../../src/pfe/graph/us-counterparty-features.md) : 87 séries
reçues, deux cotations sans historique obtenu, instruments non qualifiés séparés.
Ni security master historique certifié ni base mondiale exhaustive. Features
exploratoires ; sélection sur TRAIN et benchmark séparés.
