---
theme: DCM
titre: Cardiomyopathie dilatée
statut: BROUILLON — à vérifier ligne par ligne avant toute utilisation par HeartBot
---

# Cardiomyopathie dilatée (DCM)

## Définition générale
Dilatation du ventricule gauche associée à une dysfonction systolique (FE basse),
qui n'est pas expliquée par des conditions de charge anormales (hypertension,
valvulopathie) ni par une maladie coronaire. [SOURCE OUVERTE À AJOUTER]

## Critères utilisés dans ACDC (et donc par CardioSeg)
- Volume télédiastolique du VG indexé > 100 mL/m² **et** FE du VG < 40 %. [1]
- Cas ambigu : un patient dont le VG **et** le VD sont dilatés (avec ou sans
  dysfonction du VD) est classé DCM. [2]

## Ce que l'IRM cardiaque apporte en complément
- Le rehaussement tardif au gadolinium (LGE) caractérise le tissu myocardique.
- Dans la DCM, un rehaussement **intramural du septum** est le motif typiquement
  décrit ; il peut aussi être absent. [3]
- Un rehaussement sous-endocardique ou transmural dans un territoire coronaire
  oriente plutôt vers une cause ischémique (voir la fiche MINF). [4]

## Diagnostic différentiel principal dans ce projet
- **MINF** : même signature globale (VG dilaté, FE basse). La différence est
  régionale (anomalies segmentaires de contraction, cicatrice dans un territoire
  coronaire), donc invisible pour des mesures globales.

## Limites de CardioSeg pour cette catégorie
- CardioSeg ne mesure que des paramètres globaux (volumes, FE, masse) : il ne voit
  ni la contraction segment par segment, ni le rehaussement tardif.
- La confusion DCM ↔ MINF est la principale source d'erreur du classifieur.

## Sources
1. ACDC, description de la base : https://acdc.creatis.insa-lyon.fr/databases.html
2. ACDC, règles de classification des cas ambigus :
   https://acdc.creatis.insa-lyon.fr/databasesClassification.html
3. Patterns de LGE dans les cardiomyopathies non ischémiques, J Nucl Cardiol 2016 :
   https://pmc.ncbi.nlm.nih.gov/articles/PMC5116044/
4. LGE-CMR et caractéristiques angiographiques, J Cardiovasc Magn Reson 2011 :
   https://pmc.ncbi.nlm.nih.gov/articles/PMC3106751/
