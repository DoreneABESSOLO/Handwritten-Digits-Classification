# Classification d’images de chiffres manuscrits – MNIST

## 1. Introduction
Ce notebook présente une étude complète de la **classification d’images** appliquée au jeu de données **MNIST**. L’objectif est de comparer deux approches :
- un **Perceptron Multicouche (MLP)**, qui traite les images comme des vecteurs
- un **Réseau de Neurones Convolutionnel (CNN)**, qui exploite la structure spatiale des images

Le travail inclut le **prétraitement**, des **visualisations pédagogiques**, une **optimisation par GridSearch**, et une **mise en production via Flask**.

---

## 2. Chargement des données

- Base MNIST : 60 000 images d’entraînement, 10 000 images de test
- Images en niveaux de gris de taille 28×28

---

## 3. Exploration et visualisation des données

### 3.1 Visualisation d’exemples
- Affichage de chiffres aléatoires
- Vérification visuelle des labels

### 3.2 Distribution des classes
- Histogramme montrant un jeu de données équilibré
- Absence de biais de classe

---

## 4. Prétraitement des données

### 4.1 Normalisation
- Mise à l’échelle des pixels dans l’intervalle [0,1]

### 4.2 Augmentation de données
- Rotations légères (+/- 10°)
- Objectif : améliorer la robustesse du modèle

### 4.3 Vectorisation (MLP)
- Images aplaties de (28×28) vers un vecteur de dimension 784

---

## 5. Perceptron Multicouche (MLP)

### 5.1 Architecture
- Couches Dense avec activation ReLU
- Couche de sortie Softmax (10 classes)

### 5.2 Entraînement
- Optimiseur Adam
- Fonction de perte : categorical crossentropy

### 5.3 Évaluation
- Courbes d’apprentissage (loss / accuracy)
- Matrice de confusion

### 5.4 Analyse
- Bonnes performances globales
- Limitation due à l’absence de structure spatiale

---

## 6. Réseau de Neurones Convolutionnel (CNN)

### 6.1 Préparation des données
- Reshape en (28, 28, 1)

### 6.2 Architecture
- Couches convolutionnelles + pooling
- Couche Dense finale

### 6.3 Entraînement et évaluation
- Accuracy supérieure au MLP
- Meilleure généralisation

### 6.4 Visualisations avancées
- Filtres appris par la première couche
- Exemples bien classés / mal classés

---

## 7. Comparaison MLP vs CNN

| Critère | MLP | CNN |
|------|-----|-----|
| Entrée | Vecteur | Image |
| Structure spatiale | ❌ | ✅ |
| Accuracy | Bonne | Excellente |

---

## 8. Optimisation par GridSearch

- Utilisation de Scikeras + GridSearchCV
- Optimisation du nombre de neurones et du learning rate
- Validation croisée

---

## 9. Mise en production – Flask

### 9.1 Sauvegarde du modèle
- Export du CNN entraîné

### 9.2 API Flask
- Endpoint `/predict`
- Réception d’une image et prédiction du chiffre

---

## 10. Prédiction d’une image externe (cellule démo)

- Chargement d’une image PNG/JPG
- Prétraitement automatique
- Affichage de l’image et du chiffre prédit

---

## 11. Conclusion

Ce projet met en évidence l’importance du choix du modèle pour les tâches de vision par ordinateur. Le CNN surpasse le MLP grâce à sa capacité à exploiter les relations spatiales entre pixels. Les visualisations, l’optimisation et la mise en production renforcent la dimension pratique du travail.

---

## 12. Perspectives
- Extension à des images couleur
- Entraînement sur des données réelles manuscrites
- Déploiement web interactif


---

## 22. Random Search pour le CNN

Contrairement au GridSearch, le Random Search explore aléatoirement l’espace des hyperparamètres. À budget de calcul égal, il est souvent plus efficace.

```python
from sklearn.model_selection import RandomizedSearchCV
from scikeras.wrappers import KerasClassifier
from scipy.stats import loguniform

cnn_clf = KerasClassifier(
    model=create_cnn,
    epochs=5,
    batch_size=128,
    verbose=0
)

param_dist = {
    "model__filters": [16, 32, 64],
    "model__dense_units": [64, 128, 256],
    "model__lr": loguniform(1e-4, 1e-2)
}

random_search = RandomizedSearchCV(
    cnn_clf,
    param_distributions=param_dist,
    n_iter=8,
    cv=3,
    random_state=42
)

random_search.fit(x_gs, y_gs)

print("Meilleurs paramètres Random Search :")
print(random_search.best_params_)
```

---

## 23. Hyperband (Keras Tuner)

Hyperband alloue dynamiquement les ressources : beaucoup de modèles sont entraînés brièvement, seuls les meilleurs continuent.

```python
import keras_tuner as kt

def build_cnn(hp):
    model = Sequential([
        Conv2D(hp.Choice('filters', [16, 32, 64]), 3, activation='relu', input_shape=(28,28,1)),
        MaxPooling2D(2),
        Conv2D(hp.Choice('filters_2', [32, 64, 128]), 3, activation='relu'),
        MaxPooling2D(2),
        Flatten(),
        Dense(hp.Choice('dense_units', [64, 128, 256]), activation='relu'),
        Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            hp.Float('lr', 1e-4, 1e-2, sampling='log')
        ),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


tuner = kt.Hyperband(
    build_cnn,
    objective='val_accuracy',
    max_epochs=10,
    factor=3,
    directory='tuning',
    project_name='cnn_hyperband'
)

tuner.search(x_train_cnn, y_train_cat, validation_split=0.1)

best_model = tuner.get_best_models(1)[0]
```

