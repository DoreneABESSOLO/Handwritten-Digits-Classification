# À Propos du Dataset

## Contexte

MNIST est un sous-ensemble d'un ensemble plus large disponible auprès du NIST (copié depuis [http://yann.lecun.com/exdb/mnist/](http://yann.lecun.com/exdb/mnist/))

## Contenu

La base de données MNIST de chiffres manuscrits contient un ensemble d'entraînement de 60 000 exemples et un ensemble de test de 10 000 exemples. Quatre fichiers sont disponibles :

- **train-images-idx3-ubyte.gz** : images de l'ensemble d'entraînement (9 912 422 octets)
- **train-labels-idx1-ubyte.gz** : étiquettes de l'ensemble d'entraînement (28 881 octets)
- **t10k-images-idx3-ubyte.gz** : images de l'ensemble de test (1 648 877 octets)
- **t10k-labels-idx1-ubyte.gz** : étiquettes de l'ensemble de test (4 542 octets)

## Comment lire les données

Voir [exemple de lecteur MNIST](https://www.kaggle.com/hojjatk/read-mnist-dataset)

## Remerciements

- Yann LeCun, Courant Institute, NYU
- Corinna Cortes, Google Labs, New York
- Christopher J.C. Burges, Microsoft Research, Redmond

## Inspiration

De nombreuses méthodes ont été testées avec cet ensemble d'entraînement et cet ensemble de test (voir [http://yann.lecun.com/exdb/mnist/](http://yann.lecun.com/exdb/mnist/) pour plus de détails)