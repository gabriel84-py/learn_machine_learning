import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Charger les données
cancer_file_path = '/Users/gabrieljeanvermeille/PycharmProjects/ML_journey/data/breast_cancer_bd.csv'
cancer_data = pd.read_csv(cancer_file_path, na_values='?')
cancer_data = cancer_data.dropna()

# Séparer cible et features
y = cancer_data['Class'].reset_index(drop=True)

features = ['Clump Thickness', 'Uniformity of Cell Size',
            'Uniformity of Cell Shape', 'Marginal Adhesion',
            'Single Epithelial Cell Size', 'Bare Nuclei', 'Bland Chromatin',
            'Normal Nucleoli', 'Mitoses']

"""

[« Épaisseur de l'amas », « Uniformité de la taille des cellules », « Uniformité de la forme des cellules », « Adhésion marginale », « Taille d'une cellule épithéliale unique », « Noyaux nus », « Chromatine neutre », « Nucléoles normaux », « Mitoses »]
"""


X = cancer_data[features].reset_index(drop=True)

# Créer le modèle
rf_model = RandomForestClassifier(random_state=1)

# Validation croisée stratifiée pour avoir des splits équilibrés
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)

accuracy_scores = cross_val_score(rf_model, X, y, cv=skf, scoring='accuracy')
precision_scores = cross_val_score(rf_model, X, y, cv=skf, scoring='precision_macro')
recall_scores = cross_val_score(rf_model, X, y, cv=skf, scoring='recall_macro')
f1_scores = cross_val_score(rf_model, X, y, cv=skf, scoring='f1_macro')

print("Cross-validated metrics:")
print(f"Accuracy: {accuracy_scores.mean():.3f}")
print(f"Precision: {precision_scores.mean():.3f}")
print(f"Recall: {recall_scores.mean():.3f}")
print(f"F1-score: {f1_scores.mean():.3f}")

# Optionnel : entraîner sur tout le dataset et afficher la confusion matrix
rf_model.fit(X, y)
preds = rf_model.predict(X)
print("Confusion matrix on full dataset:")
print(confusion_matrix(y, preds))
