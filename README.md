# Animals-10 : CNN entraîné de zéro vs transfert d'apprentissage

Master IA · Cohorte de mars · Partie 7 et devoir.

## Auteur

| | |
|---|---|
| **Nom** | POULI |
| **Prénom** | Epiphane-Gédéon |
| **Vidéo de présentation** | <https://youtu.be/getgamqLEpw> |

Classification d'images d'animaux en **10 classes** (Animals-10). On compare :

- **A : un CNN entraîné de zéro** (5 blocs `Conv → BatchNorm → ReLU → MaxPool`, Dropout, 0,98 M de paramètres) ;
- **B : un ResNet-18 préentraîné sur ImageNet** (poids `IMAGENET1K_V1`), dont `layer4` et une nouvelle tête sont fine-tunés (8,4 M de paramètres entraînables sur 11,2 M).

Chaque famille est entraînée avec **SGD** (momentum 0,9, Nesterov) et **Adam**, soit 4 expériences : A1, A2, B1, B2.

**Résultat principal.** Sur le même test (3 927 images), le modèle B atteint un F1 macro de **0,974** (accuracy 97,7 %) et le modèle A un F1 macro de **0,723** (accuracy 74,4 %). L'écart est très grand ; le CNN de zéro n'avait cependant pas fini de converger après 15 époques (voir l'analyse).

## 1. Environnement

| Élément | Valeur |
|---|---|
| Matériel | Google Colab, GPU **Tesla T4** |
| Python / PyTorch / Torchvision | 3.13 / 2.14.1 (CUDA 13.0) / 0.29.1 (voir `results/environment.json`) |
| NumPy | 2.4.6 |
| Précision | mixte (`torch.autocast` fp16) sur GPU |
| Durée mesurée | ≈ 27 min par entraînement de 15 époques (≈ 108 s par époque) ; recherche de LR : 12 essais de ≈ 2 min |

Installation locale : `pip install -r requirements.txt`. Les graines sont fixées (`SEED = 42`, `cudnn.deterministic = True`), mais des résultats **identiques bit à bit** ne sont pas garantis entre machines.

## 2. Données

- **Source :** <https://www.kaggle.com/datasets/alessiocorrado99/animals10> (dossier `raw-img/`, un sous-dossier par classe, noms italiens).
- **Version du dataset :** _(à compléter : version affichée par Kaggle)_ · **Téléchargé le :** _(à compléter)_
- **Contenu :** 26 179 images ; les données ne sont **pas** dans ce dépôt.
- **Organisation attendue :** `data/animals10/raw-img/<classe>/*.jpeg`. Le notebook cherche aussi automatiquement `/kaggle/input/animals10/raw-img` et `/content/data/animals10/raw-img`, ou la variable d'environnement `ANIMALS_DATA_ROOT`.
- **Téléchargement :** manuel depuis Kaggle (archive à décompresser), ou `kagglehub.dataset_download('alessiocorrado99/animals10')` (cellule commentée du notebook).

| Classe (dossier) | Français | Images | Part |
|---|---|---:|---:|
| `cane` | Chien | 4 863 | 18,6 % |
| `cavallo` | Cheval | 2 623 | 10,0 % |
| `elefante` | Éléphant | 1 446 | 5,5 % |
| `farfalla` | Papillon | 2 112 | 8,1 % |
| `gallina` | Poule | 3 098 | 11,8 % |
| `gatto` | Chat | 1 668 | 6,4 % |
| `mucca` | Vache | 1 866 | 7,1 % |
| `pecora` | Mouton | 1 820 | 7,0 % |
| `ragno` | Araignée | 4 821 | 18,4 % |
| `scoiattolo` | Écureuil | 1 862 | 7,1 % |

Le corpus est déséquilibré : rapport 3,36 entre la classe la plus représentée (Chien) et la moins représentée (Éléphant). Un classifieur qui prédit toujours « Chien » aurait 18,6 % d'accuracy, d'où l'usage de métriques macro. `class_to_idx` (`artifacts/class_to_idx.json`) : `cane 0, cavallo 1, elefante 2, farfalla 3, gallina 4, gatto 5, mucca 6, pecora 7, ragno 8, scoiattolo 9`.

**Audit qualité** (`artifacts/audit.csv`, `artifacts/exclusions.csv`) : lecture complète de chaque fichier et empreinte MD5.
- 0 image illisible, **0 doublon exact** (aucune exclusion). Les doublons *approchés* (redimensionnés, recompressés) ne sont pas détectés.
- Modes couleur : 26 128 RGB, 49 RGBA, 1 niveau de gris, 1 CMYK (tous convertis en RGB par `ImageFolder`).
- Tailles très variables : de 57 à 6 720 px, médiane 300 × 225 ; d'où `Resize` + `CenterCrop` pour former des lots.
- **Étiquettes bruitées** : les erreurs les plus confiantes du meilleur modèle montrent des images manifestement mal étiquetées (voir §6). Elles n'ont **pas** été supprimées.

## 3. Protocole commun

- **Split stratifié 70 / 15 / 15**, graine 42, effectué **une seule fois** et partagé par toutes les expériences : `artifacts/split.csv` (18 325 train / 3 927 validation / 3 927 test). Aucun fichier partagé entre partitions (vérifié par assertions).
- **Augmentation (train uniquement)** : `RandomResizedCrop(224, scale=(0.6, 1))`, flip horizontal, `ColorJitter(0.2, 0.2, 0.2)`. **Validation et test** : `Resize(256)` + `CenterCrop(224)`, déterministes. Normalisation ImageNet (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`) pour les deux familles, afin de contrôler cette variable.
- **Budget identique** pour les 4 expériences : images 224 × 224, batch 64, 15 époques maximum, arrêt anticipé avec patience 5 sur le F1 macro de validation (jamais déclenché : toutes ont fait 15 époques), `CrossEntropyLoss` sur 10 logits (pas de Softmax avant la perte), weight decay 1e-4, scheduler cosinus.
- **Métriques à chaque époque** (train et validation) : loss moyenne par image, accuracy, précision / rappel / F1 **macro** (`average='macro'`, `labels=range(10)`, `zero_division=0`), calculés sur **toutes les prédictions de l'époque**. Les métriques de train sont mesurées **avec augmentation et Dropout actif**.
- **Recherche du learning rate** : pour chaque couple (famille, optimiseur), 3 valeurs, 3 époques sur 30 % du train (sans scheduler), critère F1 macro de validation. Le test n'est jamais utilisé pour régler quoi que ce soit.
- **Sélection** : meilleur checkpoint de chaque entraînement selon le F1 macro de validation ; une configuration par famille retenue sur la validation ; test final évalué **une seule fois** sur ces deux checkpoints.

## 4. Modèles

**A : CNN de zéro** (`SmallCNN`). 5 blocs `Conv3×3 (sans biais) → BatchNorm → ReLU → MaxPool2` de 32, 64, 128, 256, 256 canaux, initialisation de Kaiming, `AdaptiveAvgPool` global, `Dropout(0,5)`, `Linear(256, 10)`.
- *BatchNorm* juste après chaque convolution, avant la non-linéarité : stabilise l'optimisation et tolère des learning rates plus grands.
- *Dropout* uniquement dans la tête, juste avant la couche linéaire : c'est là que la régularisation agit sur la représentation finale, sans perturber l'extraction de traits dans les convolutions.

**B : transfert (ResNet-18, `IMAGENET1K_V1`).** Tête remplacée par `Dropout(0,3) + Linear(512, 10)`.
- *Couches gelées :* `conv1`, `bn1`, `layer1` à `layer3`. *Entraînées :* `layer4` et la nouvelle tête.
- *Justification :* les couches basses captent des motifs génériques (bords, textures) qu'il est inutile de réécrire ; `layer4` adapte les traits de haut niveau aux animaux, pour un coût bien inférieur à un fine-tuning complet.
- *BatchNorm :* ceux des couches gelées restent en mode `eval()` pendant l'entraînement (statistiques ImageNet conservées) ; ceux de `layer4`, entraînés, passent en mode `train()`.

## 5. Résultats

### 5.1 Recherche de learning rate (F1 macro de validation, entraînement court)

| Expérience | LR testés → F1 val | LR retenu |
|---|---|---|
| A1 (CNN + SGD) | 0,1 → 0,185 · 0,03 → 0,219 · **0,01 → 0,251** | 0,01 |
| A2 (CNN + Adam) | 1e-3 → 0,350 · **3e-4 → 0,372** · 1e-4 → 0,310 | 3e-4 |
| B1 (ResNet + SGD) | 0,1 → 0,882 · 0,03 → 0,936 · **0,01 → 0,954** | 0,01 |
| B2 (ResNet + Adam) | 1e-3 → 0,932 · 3e-4 → 0,950 · **1e-4 → 0,957** | 1e-4 |

Pour A1, B1 et B2, le meilleur LR est la **plus petite valeur testée** : l'optimum peut se situer en dessous de la grille (limite).

### 5.2 Les quatre expériences

| Expérience | Famille | Optimiseur | LR | Params entraînables | Meilleure époque | F1 macro val | Acc. val | Durée |
|---|---|---|---:|---:|---:|---:|---:|---:|
| A1 | CNN de zéro | SGD | 0,01 | 981 802 | 15 / 15 | 0,6933 | 0,7207 | 26,9 min |
| **A2** | CNN de zéro | Adam | 3e-4 | 981 802 | 15 / 15 | **0,7245** | 0,7456 | 27,7 min |
| B1 | Transfert | SGD | 0,01 | 8 398 858 | 11 / 15 | 0,9740 | 0,9763 | 26,8 min |
| **B2** | Transfert | Adam | 1e-4 | 8 398 858 | 13 / 15 | **0,9740** | 0,9761 | 26,9 min |

Hyperparamètres communs : batch 64, 15 époques, scheduler cosinus, weight decay 1e-4, matériel T4. Historiques complets : `results/final/*_history.csv`, tableau : `results/experiments.csv`, courbes : `results/courbes.png` et `results/convergence_val_f1.png`.

Modèles retenus sur la validation : **A2** (famille A) et **B2** (famille B). B1 et B2 ont le même F1 de validation à 4e-5 près (0,97398 contre 0,97402) : le choix de B2 est **mécanique** et la différence n'est pas significative.

### 5.3 Test final (3 927 images, évalué une seule fois)

| Modèle | Époque | F1 val | Loss test | Accuracy | Précision macro | Rappel macro | **F1 macro** |
|---|---:|---:|---:|---:|---:|---:|---:|
| A2 (CNN + Adam) | 15 | 0,7245 | 0,793 | 0,7438 | 0,7473 | 0,7051 | **0,7226** |
| B2 (ResNet + Adam) | 13 | 0,9740 | 0,094 | 0,9768 | 0,9743 | 0,9742 | **0,9742** |

Les scores de test sont très proches de ceux de la validation (0,7226 contre 0,7245 ; 0,9742 contre 0,9740) : la sélection sur la validation n'a pas biaisé le test.

### 5.4 Par classe (test)

| Classe | Effectif | A2 préc. | A2 rappel | A2 F1 | B2 préc. | B2 rappel | B2 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chien | 730 | 0,629 | 0,799 | 0,704 | 0,978 | 0,984 | 0,981 |
| Cheval | 393 | 0,746 | 0,657 | 0,698 | 0,977 | 0,967 | 0,972 |
| Éléphant | 217 | 0,814 | 0,664 | 0,731 | 0,977 | 0,977 | 0,977 |
| Papillon | 317 | 0,871 | 0,789 | 0,828 | 0,984 | 0,981 | 0,983 |
| Poule | 465 | 0,800 | 0,824 | 0,811 | 0,979 | 0,983 | 0,981 |
| Chat | 250 | 0,679 | 0,576 | 0,623 | 0,980 | 0,976 | 0,978 |
| Vache | 280 | 0,674 | 0,568 | 0,616 | 0,944 | 0,954 | 0,949 |
| Mouton | 273 | 0,692 | 0,634 | 0,662 | 0,946 | 0,960 | 0,953 |
| Araignée | 723 | 0,848 | 0,894 | 0,870 | 0,990 | 0,986 | 0,988 |
| Écureuil | 279 | 0,721 | 0,649 | 0,683 | 0,989 | 0,975 | 0,982 |

Matrices de confusion : `results/confusion_A2_cnn_adam.png`, `results/confusion_B2_resnet_adam.png` (version en effectifs et normalisée par ligne). Détails : `results/test_par_classe_*.csv`.

## 6. Analyse

*Les **observations** sont tirées des chiffres et figures ci-dessus ; les **hypothèses** sont des explications plausibles que cette étude ne teste pas.*

**Convergence et surapprentissage.** *Observations :* le modèle B est quasi optimal dès la première époque (F1 de validation 0,955), atteint environ 0,97 à l'époque 3 et n'évolue ensuite que dans un bruit de ±0,003 ; son meilleur checkpoint (époque 11 pour B1, 13 pour B2) correspond donc à une différence de l'ordre du bruit. Il surapprend nettement : F1 de train 0,999 contre 0,974 en validation, loss de train qui tombe à 0,006 alors que la loss de validation reste vers 0,10. Le CNN A progresse lentement et régulièrement (F1 de validation 0,32 à l'époque 1, 0,72 à l'époque 15) ; son meilleur checkpoint est la **dernière époque** et la courbe monte encore : il est **sous-entraîné** et non pas convergé. Son F1 de train (0,68) est inférieur à celui de validation (0,72) parce que le train est mesuré avec augmentation et Dropout actif, ce n'est pas un signe de sous-apprentissage au sens usuel. *Hypothèse :* avec plus d'époques, le CNN améliorerait son score ; l'écart avec le transfert se réduirait sans doute mais, vu la taille du corpus (18 k images d'entraînement), il ne serait probablement pas comblé.

**Classes difficiles et erreurs.** *Observations :* pour A2, les cinq confusions les plus fréquentes ont toutes **Chien** comme classe prédite (Chat → Chien : 65, Cheval → Chien : 58, Vache → Chien : 51, Poule → Chien : 46, Écureuil → Chien : 38), d'où une précision basse sur Chien (0,63) ; les classes les plus faibles sont Vache (F1 0,62), Chat (0,62) et Mouton (0,66), les meilleures Araignée (0,87) et Papillon (0,83). Pour B2, les classes les plus faibles sont Vache (0,949) et Mouton (0,953), confondues entre elles (6 Vache prédites Mouton, 5 Mouton prédits Vache) et avec Cheval. *Hypothèse :* A2 se rabat sur la classe majoritaire (18,6 % du corpus) quand l'image est ambiguë, ce qui est cohérent avec le déséquilibre, sans que nous l'ayons testé (par exemple avec une loss pondérée). Vache, Mouton et Cheval partagent des fonds (prairies) et des silhouettes de quadrupèdes.

*Erreurs commentées de B2 (les plus confiantes, 91 erreurs au total sur 3 927 images, d'après `results/erreurs_B2_resnet_adam.png`)* :
1. `mucca/OIP-Clk22EfdRb623jSiUv3E6wHaEc.jpeg`, Vache prédite **Poule** (1,00) : l'image montre des poules ; **étiquette erronée**, la prédiction est correcte.
2. `mucca/OIP-G725phaTAmA_QdNdnqIWTwHaE8.jpeg`, Vache prédite **Cheval** (1,00) : l'image montre un cheval ; **étiquette erronée**.
3. `scoiattolo/OIP-uw1eVwUgXCHiBkVA5yU-wwHaFj.jpeg`, Écureuil prédit **Chien** (1,00) : l'image montre un chien (type yorkshire) ; **étiquette erronée**.
4. `mucca/OIP-MCW7-Sx3KUR2oJNYDoaLSgEsDq.jpeg`, Vache prédite **Cheval** (1,00) : un cheval sombre dans un pré ; **étiquette erronée**.
5. `gatto/934.jpeg`, Chat prédit **Chien** (1,00) : un grand chien sur un canapé, un éventuel chat étant petit et peu visible ; image **ambiguë** (plusieurs animaux), la classe attendue dépend de l'animal « principal ».
6. `mucca/OIP-YdR76TbJ0eE6yI1T4cMVaQHaFc.jpeg`, Vache prédite **Mouton** (1,00) : troupeau en noir et blanc avec des animaux clairs, bétail éloigné et de petite taille ; **confusion réelle** (qualité de l'image, objets petits).

*Erreurs commentées de A2 (d'après `results/erreurs_A2_cnn_adam.png`)* : 1. `cane/OIP-0Rsy7qeIHwybwdB-hh-0uAHaHF.jpeg`, Chien prédit Éléphant (0,97) : gros chien gris massif au pelage gris, *hypothèse :* la couleur grise et la corpulence guident le modèle. 2. `gallina/OIP-jWyyPIdqY9BwyoreibH0mAHaD4.jpeg`, Poule prédite Araignée (0,96) : gros plan sur du plumage sans tête, motif écailleux sans forme d'animal reconnaissable. 3. `cane/OIP-sFFjGS6Y3h_dt1g3p1_i-gHaFj.jpeg`, Chien prédit Araignée (0,94) : chien derrière un grillage ; *hypothèse :* le quadrillage évoque une toile. 4. `cane/OIP-V5jnwH1txyOjlmY8MQRuWQHaFj.jpeg`, Chien prédit Papillon (0,92) : petit chien noir et feu, habillé de rouge et allongé ; pose et couleurs atypiques. 5. `cane/OIP-nHDC_xUamTSUHvvdxDCilwHaE7.jpeg`, Chien prédit Poule (0,90) : deux petits chiens clairs, de taille et de couleur proches d'une poule blanche. 6. `scoiattolo/OIP-oSkFGrwRT45pEO515fFkjQHaE6.jpeg`, Écureuil prédit Araignée (0,89) : écureuil noir en silhouette sur un tronc, petit et sombre sur un fond de branches. Parmi ces six images, aucune ne semble mal étiquetée : A2 se trompe sur des images correctes, apparemment sur des indices de couleur ou de texture (hypothèse).

Au vu de ces erreurs, une part importante des erreurs de B2 vient du **bruit d'étiquettes du corpus** et non du modèle : l'accuracy de 97,7 % est donc probablement proche du plafond atteignable sans nettoyer les étiquettes. Nous n'avons examiné que les six erreurs les plus confiantes, pas toutes les 91 : la proportion d'étiquettes erronées parmi elles n'est pas mesurée.

**Optimiseur et coût.** *Observations :* chez A, Adam est meilleur que SGD (F1 de validation 0,725 contre 0,693, soit 3 points) ; chez B, SGD et Adam sont à égalité (0,9740), à l'intérieur de l'incertitude d'une seule graine, ce qui interdit de conclure à un meilleur optimiseur. Les LR retenus sont les plus petits testés pour A1, B1 et B2 (§5.1), donc l'effet de l'optimiseur reste incomplètement exploré. Les quatre entraînements durent environ 27 min chacun et une époque dure environ 108 s quelle que soit la famille, alors que B a 8,6 fois plus de paramètres entraînables : *hypothèse :* le goulot est le chargement et le décodage des images (CPU), non le calcul du réseau ; **la durée mesurée ne reflète donc pas le coût propre des modèles**. Le compromis est net : pour le même budget, le transfert donne 0,974 de F1 contre 0,72, il demande aussi des poids préentraînés.

## 7. Limites et pistes d'amélioration

**Limites.**
- Une seule graine (42) : pas d'intervalle de confiance ; B1 et B2 ne sont pas distinguables.
- Recherche de learning rate courte (3 époques, 30 % du train) et grille dont l'optimum est au bord pour 3 expériences sur 4.
- Budget fixé à 15 époques : le CNN de zéro n'a pas convergé.
- Doublons approchés non détectés ; étiquettes bruitées non nettoyées, ce qui plafonne les scores et rend les 91 erreurs de B2 difficiles à interpréter.
- Durées dominées par l'entrée/sortie, donc non comparables en tant que coût de calcul.
- Seuls les deux modèles retenus ont été évalués sur le test.

**Pistes réalistes.** (1) Plusieurs graines et moyenne ± écart-type ; (2) élargir la grille de LR vers le bas et le chargement des données plus rapide (plus de workers, cache d'images redimensionnées) ; (3) entraîner le CNN plus longtemps ou ajouter des connexions résiduelles ; (4) loss pondérée ou échantillonnage équilibré pour réduire le biais vers Chien ; (5) fine-tuning complet avec learning rates différenciés, MixUp/CutMix ou label smoothing ; (6) audit et correction des étiquettes sur les erreurs les plus confiantes.

## 8. Reproduire les expériences

Structure du dépôt :

```text
├── notebook.ipynb        # tout le code, exécuté avec ses sorties
├── README.md
├── requirements.txt
├── .gitignore
├── artifacts/            # split.csv, class_to_idx.json, protocol.json, audit.csv, exclusions.csv
└── results/              # historiques CSV (search/ et final/), tableaux, figures
```

1. Ouvrir `notebook.ipynb` sur Colab ou Kaggle avec un **GPU** et Internet (téléchargement des poids ResNet-18). Sur Colab, monter Drive, placer `archive.zip` sur Drive, puis décompresser dans `/content/data/animals10` (cellule d'initialisation à ajouter en tête).
2. Exécuter **les cellules dans l'ordre** : sections 0 à 5 (configuration, audit, partitions, loaders), 6 et 7 (modèles, boucle d'entraînement), 8 (recherche de LR), **9 (les quatre expériences A1, A2, B1, B2)**, 10 (tableaux et courbes), 11 (test final), 12 (analyse).
3. Paramètres modifiables dans la cellule *Configuration* : `DEBUG`, `BATCH_SIZE`, `MAX_EPOCHS`, `PATIENCE`, `SEARCH_EPOCHS`, `SEARCH_TRAIN_FRAC`. `DEBUG = True` (ou `ANIMALS_DEBUG=1`) vérifie le pipeline en quelques minutes sur un petit sous-ensemble ; sorties dans `results_debug/`.
4. Un entraînement dont le `*_summary.json` existe est sauté à la relance ; `FORCE_RERUN = True` pour tout refaire.
5. **Sélection et rechargement :** la section 11 choisit, par famille, l'expérience au meilleur F1 macro de validation, recharge son checkpoint (`checkpoints/<nom>.pt`, non versionné) avec `torch.load(...)` puis `build_model(ck['model_config'], pretrained=False)` + `load_state_dict(ck['state_dict'])`, et évalue sur le test. Le checkpoint contient aussi `class_to_idx`, l'époque, le F1 de validation et le prétraitement.

Les checkpoints `.pt` ne sont pas dans le dépôt : ils se **régénèrent** en exécutant la section 9.
