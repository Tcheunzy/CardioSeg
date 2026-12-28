---
theme: MINF
titre: Séquelle d'infarctus du myocarde
statut: BROUILLON — à vérifier ligne par ligne avant toute utilisation par HeartBot
---

# Séquelle d'infarctus du myocarde (MINF)

## Critères utilisés dans ACDC (et donc par CardioSeg)
- FE du VG < 40 % et plusieurs segments myocardiques avec une contraction
  anormale. [1]
- Cas ambigus classés MINF dans ACDC [2] :
  - FE < 40 % avec un épaississement local du myocarde ;
  - VG dilaté et FE basse, mais anomalies de contraction limitées à quelques
    segments (la dilatation est alors une adaptation à l'infarctus).

## Classification de l'insuffisance cardiaque selon la FE
- FE ≤ 40 % : FE réduite ; 41 à 49 % : FE modérément réduite ; ≥ 50 % : FE
  préservée. [3]

## Ce que l'IRM cardiaque apporte en complément
- Une cardiomyopathie est classée ischémique lorsqu'il existe un rehaussement
  tardif sous-endocardique et/ou transmural dans un territoire coronaire. [4]

## Diagnostic différentiel principal dans ce projet
- **DCM** : même signature globale. Seules des données régionales (contraction
  segmentaire, rehaussement tardif) permettent de trancher.

## Limites de CardioSeg pour cette catégorie
- CardioSeg n'analyse ni la contraction segmentaire ni le rehaussement tardif.
- La confusion DCM ↔ MINF est la principale source d'erreur du classifieur.

## Sources
1. ACDC, description de la base : https://acdc.creatis.insa-lyon.fr/databases.html
2. ACDC, règles de classification des cas ambigus :
   https://acdc.creatis.insa-lyon.fr/databasesClassification.html
3. Revue sur la définition universelle de l'insuffisance cardiaque (2022) :
   https://pmc.ncbi.nlm.nih.gov/articles/PMC9383181/
4. LGE-CMR et caractéristiques angiographiques, J Cardiovasc Magn Reson 2011 :
   https://pmc.ncbi.nlm.nih.gov/articles/PMC3106751/
