# Atelier1_DeepLearning
# Deep Learning Lab 1 - Classification & Regression avec PyTorch

## Objectif
Ce projet implémente des architectures de réseaux de neurones profonds (DNN/MLP) pour des tâches de régression et de classification multi-classes.

## Partie 1 : Régression (NYSE Dataset)

### Dataset
- Source : [NYSE Dataset](https://www.kaggle.com/datasets/dgawlik/nyse)
- Variables : date, symbol, open, high, low, close, volume
![alt text](image-1.png)
![alt text](image-2.png)
![alt text](image-3.png)
### Résultats
- **Meilleurs hyperparamètres** :Best Params: {'epochs': 20, 'hidden_sizes': [64, 32, 16], 'lr': 0.001, 'optimizer': 'Adam'}
Best MSE: 0.0044
Test MSE: 1.9519
- **R² Score** : Unscaled R2 - Train: -0.9760, Val: 0.9778
- **Technique de régularisation la plus efficace** : Best regularization technique: Early Stopping
MSE: 0.0010, R²: 0.9990

### Visualisations
![alt text](image.png)

## Partie 2 : Classification (Predictive Maintenance)

### Dataset
- Source : [Predictive Maintenance Dataset](https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification)
- Nombre de classes : 11
![alt text](image-4.png)
![alt text](image-5.png)

### Prétraitement
- SMOTE appliqué pour équilibrer les classes
- Normalisation StandardScaler

### Résultats 
#### Métriques globales (Test set)
- **Accuracy** : 0.9790
- **Precision**: 0.5736
- **Recall (Sensitivity)**: 0.4788
- **F1-Score**: 0.5134

#### Métriques par classe:
![alt text](image-6.png)

![alt text](image-7.png)
## Apprentissages clés
1. L'importance de la normalisation des données
2. Impact du déséquilibre des classes
3. Efficacité des différentes techniques de régularisation
4. GridSearch pour l'optimisation des hyperparamètres

## Technologies
- PyTorch
- Scikit-learn
- Pandas, NumPy
- Matplotlib, Seaborn
- Imbalanced-learn (SMOTE)