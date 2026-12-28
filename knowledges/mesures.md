---
theme: MESURES
titre: Les mesures calculées par CardioSeg
statut: BROUILLON — à vérifier ligne par ligne avant toute utilisation par HeartBot
---

# Les mesures calculées par CardioSeg

## Comment les volumes sont obtenus
- L'IRM fournit une pile de coupes petit axe, de la base à l'apex, à deux
  instants : la fin de diastole (ED, cœur le plus rempli) et la fin de systole
  (ES, cœur le plus contracté).
- Sur chaque coupe, le modèle délimite le VG, le myocarde et le VD. Le volume
  d'une structure est la somme de ses voxels multipliée par le volume d'un voxel
  (méthode de sommation des disques, dite de Simpson).

## Définitions
- **VTD / VTS** : volumes de la cavité en fin de diastole / fin de systole (mL).
- **FE (fraction d'éjection)** = (VTD − VTS) / VTD × 100 (%).
- **Masse myocardique** = volume du myocarde en fin de diastole × 1,05 g/mL.
- **Indexation** : division par la surface corporelle, calculée avec la formule
  de Mosteller : √(taille en cm × poids en kg / 3600) (m²).

## Seuils utilisés par CardioSeg (issus des définitions d'ACDC) [1]
| Mesure | Anormal si |
|---|---|
| FE du VG | < 40 % |
| Volume télédiastolique du VG indexé | > 100 mL/m² |
| FE du VD | < 40 % |
| Volume télédiastolique du VD indexé | > 110 mL/m² |
| Masse du VG indexée (critère ACDC de la HCM) | > 110 g/m² |
| Rapport masse / volume du VG | > 1,0 g/mL |

Le seuil du rapport masse / volume n'est **pas** un seuil clinique publié : il a
été choisi pendant l'exploration des données du projet, comme approximation de
l'épaississement des parois.

## Classes de FE en insuffisance cardiaque [2]
- ≤ 40 % : FE réduite ; 41 à 49 % : FE modérément réduite ; ≥ 50 % : FE préservée.

## Précision des mesures automatiques (validation croisée, 100 patients)
- Volumes du VG : corrélation ≥ 0,99 avec les valeurs expertes.
- FE du VG : corrélation de 0,97, biais moyen de −0,5 point.
- FE du VD : corrélation de 0,89 : la mesure la moins fiable.
- Les erreurs se concentrent sur les coupes de la base et de l'apex (effet de
  volume partiel avec des coupes de 5 à 10 mm d'épaisseur).

## Sources
1. ACDC, description de la base : https://acdc.creatis.insa-lyon.fr/databases.html
2. Revue sur la définition universelle de l'insuffisance cardiaque (2022) :
   https://pmc.ncbi.nlm.nih.gov/articles/PMC9383181/
