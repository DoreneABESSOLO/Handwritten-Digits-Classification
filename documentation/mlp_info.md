# Implémentaion d'un Multilayer Perceptron (MLP) pour la Classification de Chiffres Manuscrits

Ce document décrit l'implémentation d'un Perceptron Multicouches (MLP) pour la classification de chiffres manuscrits en utilisant le dataset MNIST. Le MLP est un type de réseau de neurones artificiels composé de plusieurs couches de neurones, permettant de modéliser des relations complexes dans les données.

## Architecture du MLP
L'architecture du MLP utilisée dans ce projet comprend :
- **Couche d'entrée** : 784 neurones (28x28 pixels aplatis)
- **Couches cachées** : 2 couches avec 128 et 64 neurones respectivement, utilisant la fonction d'activation ReLU.
- **Couche de sortie** : 10 neurones (un pour chaque chiffre de 0 à 9) avec une fonction d'activation softmax.

## Entraînement du Modèle
Le modèle est entraîné en utilisant la rétropropagation avec l'algorithme de descente de gradient stochastique (SGD). La fonction de perte utilisée est l'entropie croisée, adaptée pour les problèmes de classification multi-classes.