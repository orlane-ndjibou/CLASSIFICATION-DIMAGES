# 🧟‍♂️👨 Minecraft CNN — Villageois vs Zombie

Projet pédagogique d'introduction aux **réseaux de neurones convolutifs (CNN)**, avec un thème Minecraft : entraîner un modèle à distinguer un villageois d'un zombie à partir d'une image.

Le notebook part des bases (qu'est-ce qu'un filtre, qu'est-ce qu'une convolution) puis construit, entraîne et analyse un vrai CNN sur un petit dataset d'images.

## 📁 Contenu

| Fichier | Description |
|---|---|
| `Minecraft_CNN_Villageois_vs_Zombie.ipynb` | Le notebook principal (Google Colab ou Jupyter local) |
| `dataset/` | Tes images d'entraînement (non fourni, à créer — voir ci-dessous) |

## 🗂️ Structure attendue du dataset

```
datasets/
├── villager/
│   ├── img1.png
│   ├── img2.png
│   └── ...
└── zombie/
    ├── img1.png
    ├── img2.png
    └── ...
```

- Sur **Google Colab** : compresse ce dossier en `datasets.zip` et upload-le quand le notebook te le demande.
- En **local** : place le dossier `datasets/` à côté du notebook (le chemin `./datasets` est déjà configuré).

> 💡 Plus tu as d'images variées (angles, distances, éclairages, arrière-plans différents), meilleur sera le modèle. En dessous d'une vingtaine d'images par classe, attends-toi à un fort risque de sur-apprentissage (voir section Limites).

## 📓 Structure du notebook

1. **Comprendre le principe de filtre** — applique des noyaux de convolution (identité, contours verticaux/horizontaux) sur une image de démo, à la main avec OpenCV. Tu peux utiliser une image générée automatiquement (par défaut) ou uploader ta propre capture d'écran en passant `USE_MY_OWN_SCREENSHOT = True`.
2. **Une image est une information** — visualise une image comme une matrice de pixels.
3. **La convolution** — applique manuellement une convolution avec `scipy.ndimage.convolve` pour bien comprendre le mécanisme avant de passer à Keras.
4. **Le CNN : Villageois vs Zombie** — le cœur du projet :
   - chargement du dataset (`image_dataset_from_directory`)
   - architecture : augmentation de données → 3 blocs Conv2D/MaxPooling (16→32→64 filtres) → Dropout → Dense
   - entraînement avec `EarlyStopping` (s'arrête automatiquement si le modèle arrête de progresser)
   - courbes accuracy/loss (train vs validation)
   - prédiction sur une nouvelle image, avec un seuil de confiance pour signaler les cas incertains
5. **Comprendre ce que le CNN a appris** — visualise les *feature maps* (ce que chaque couche "voit") et les filtres appris par le réseau, couche par couche, détectées automatiquement sur le modèle entraîné.
6. **TensorBoard (optionnel)** — suivi visuel de l'entraînement.

## ▶️ Comment exécuter

1. Ouvre le notebook dans **Google Colab** (recommandé) ou Jupyter local.
2. Exécute les cellules dans l'ordre — chaque section dépend de la précédente (le modèle doit être entraîné avant la section 5, par exemple).
3. Quand c'est demandé, upload ton `dataset.zip` (Colab) ou vérifie le chemin local (`./dataset`).
4. À la fin de la section 4, tu peux uploader une image de test pour voir la prédiction du modèle.

## ⚠️ Limites connues

- **Le modèle ne connaît que 2 classes.** Face à une image qui n'est ni un villageois ni un zombie, il répondra quand même l'une des deux — le seuil de confiance (`CONFIDENCE_THRESHOLD`) atténue ça mais ne le résout pas complètement. Une vraie solution demanderait une 3ᵉ classe `autre` avec des exemples variés.
- **Petit dataset = risque de surapprentissage.** Si les courbes train/validation divergent fortement, ou si le modèle se trompe souvent sur de nouvelles images, la cause la plus probable est un dataset trop petit ou trop peu varié. Les pistes déjà en place (data augmentation, dropout, early stopping) aident, mais rien ne remplace plus de données. Pour aller plus loin, le **transfer learning** (partir d'un modèle pré-entraîné comme MobileNetV2) serait l'étape suivante logique.

## 🛠️ Dépendances

```
tensorflow
opencv-python
numpy
matplotlib
scipy
```

## 📝 Licence des assets

Ce projet n'inclut ni ne télécharge automatiquement d'images ou de textures Minecraft (propriété de Mojang/Microsoft). Le dataset d'entraînement est à constituer soi-même à partir de ses propres captures d'écran ou téléchargement sur des sites tels que Pinterest 
