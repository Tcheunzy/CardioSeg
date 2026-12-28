---
theme: HCM
titre: Cardiomyopathie hypertrophique
statut: BROUILLON — à vérifier ligne par ligne avant toute utilisation par HeartBot
---

# Cardiomyopathie hypertrophique (HCM)

## Définition générale
Augmentation de l'épaisseur de la paroi du ventricule gauche qui n'est pas
expliquée uniquement par des conditions de charge anormales. [SOURCE OUVERTE À AJOUTER]

## Critères utilisés dans ACDC (et donc par CardioSeg)
- Masse du VG indexée > 110 g/m², plusieurs segments myocardiques d'épaisseur
  > 15 mm en diastole, et FE normale. [1]
- Cas ambigu : dans ACDC, les patients HCM ont une FE du VG > 55 %. Un patient avec
  une FE < 40 % et un épaississement local est classé MINF. [2]

## Ce que l'IRM cardiaque apporte en complément
- Un rehaussement tardif intramural, en plaques, du septum hypertrophié au niveau
  des jonctions avec le VD est décrit comme typique de la HCM. [3]

## Ce que montrent les mesures de CardioSeg
- Une masse élevée par rapport au volume du VG (rapport masse / volume élevé),
  une cavité petite et une FE normale ou élevée.

## Limites de CardioSeg pour cette catégorie
- CardioSeg ne mesure pas l'épaisseur segment par segment (critère des 15 mm) :
  il utilise le rapport masse / volume comme approximation.
- En fin de systole, la cavité du VG d'un patient HCM peut être minuscule : sa
  segmentation est alors moins précise, et la FE calculée peut s'écarter
  sensiblement de la valeur réelle.

## Sources
1. ACDC, description de la base : https://acdc.creatis.insa-lyon.fr/databases.html
2. ACDC, règles de classification des cas ambigus :
   https://acdc.creatis.insa-lyon.fr/databasesClassification.html
3. Patterns de LGE dans les cardiomyopathies non ischémiques, J Nucl Cardiol 2016 :
   https://pmc.ncbi.nlm.nih.gov/articles/PMC5116044/
