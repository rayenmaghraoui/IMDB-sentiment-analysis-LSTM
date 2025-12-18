# 🎬 Analyse de Sentiments IMDB avec LSTM

Mini-projet académique de classification de sentiments pour avis de films en utilisant un modèle Deep Learning LSTM.

---

## 📋 Table des matières

1. [🎯 Objectif](#objectif)
2. [📂 Structure du Projet](#structure)
3. [🚀 Installation](#installation)
4. [📊 Utilisation](#utilisation)
5. [🏗️ Architecture du Modèle](#architecture)
6. [📈 Fonctionnalités](#fonctionnalités)
7. [🧠 Explications Techniques](#explications)

---

## 🎯 Objectif {#objectif}

Développer une application **Streamlit** complète pour l'analyse de sentiments des avis de films IMDB en utilisant un modèle **LSTM** (Long Short-Term Memory).

### ✨ Objectifs académiques

- ✅ Comprendre le pipeline complet de classification de texte
- ✅ Maîtriser le prétraitement NLP
- ✅ Implémenter un modèle LSTM pour la classification binaire
- ✅ Évaluer et interpréter les résultats
- ✅ Créer une interface utilisateur intuitive

---

## 📂 Structure du Projet {#structure}

```
LSTM/
├── IMDB Dataset.csv          # Dataset brut
├── requirements.txt            # Dépendances Python
├── train_model.py             # Script d'entraînement
├── utils.py                   # Fonctions utilitaires
├── app.py                     # Application Streamlit
├── lstm_model.h5              # Modèle entraîné (généré)
├── tokenizer.pkl              # Tokenizer (généré)
└── README.md                  # Ce fichier
```

---

## 🚀 Installation {#installation}

### Prérequis

- Python 3.8+
- pip (gestionnaire de paquets)

### Étapes d'installation

#### 1. Cloner/Télécharger le projet

```bash
cd c:\Users\rayen\Desktop\LSTM
```

#### 2. Créer un environnement virtuel (recommandé)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

#### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

#### 4. Télécharger les ressources NLTK

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

---

## 📊 Utilisation {#utilisation}

### Phase 1 : Entraînement du Modèle

Exécutez le script d'entraînement pour créer et entraîner le modèle LSTM :

```bash
python train_model.py
```

**Sortie attendue :**
- `lstm_model.h5` : Modèle entraîné
- `tokenizer.pkl` : Tokenizer sérialisé
- Métriques d'entraînement et d'évaluation

**Durée estimée :** 2-5 minutes (selon votre GPU/CPU)

### Phase 2 : Lancer l'Application

Une fois l'entraînement terminé, lancez l'application Streamlit :

```bash
streamlit run app.py
```

L'application s'ouvrira dans votre navigateur par défaut à `http://localhost:8501`

---

## 🏗️ Architecture du Modèle {#architecture}

### Structure des Couches

```
INPUT: Séquences paddées (200 tokens)
  ↓
Embedding Layer (5001 → 128 dimensions)
  ↓
LSTM 1 (64 units, return_sequences=True)
  ↓
Dropout (20%)
  ↓
LSTM 2 (32 units)
  ↓
Dropout (20%)
  ↓
Dense Layer (16 units, ReLU)
  ↓
Output Layer (1 unit, Sigmoid) → Probabilité [0, 1]
```

### Hyperparamètres

| Paramètre | Valeur |
|-----------|--------|
| **Optimizer** | Adam (lr=0.001) |
| **Loss** | Binary Crossentropy |
| **Metrics** | Accuracy |
| **Epochs** | 5 |
| **Batch Size** | 32 |
| **Vocab Size** | 5,000 mots |
| **Max Length** | 200 tokens |
| **Embedding Dim** | 128 |

---

## 📈 Fonctionnalités {#fonctionnalités}

### 🎬 Page 1 : Présentation

- 📝 Description du projet
- 📚 Contexte du dataset IMDB
- 💡 Justification du choix LSTM
- 📊 Pipeline global de l'application

### 📂 Page 2 : Chargement des Données

- 📋 Aperçu du dataset (premières lignes)
- 📊 Distribution des sentiments (graphiques)
- ⚖️ Équilibre des classes
- 📏 Statistiques sur la longueur des avis

### 🔧 Page 3 : Prétraitement NLP

- 📝 Exemple de nettoyage de texte étape par étape
- 🔤 Processus de tokenization
- 📌 Padding des séquences
- 🏷️ Encodage des labels

### 🧠 Page 4 : Modélisation LSTM

- 🏗️ Architecture complète du modèle
- ⚙️ Hyperparamètres d'entraînement
- 💡 Explications des choix architecturaux
- 🔄 Flux de données (forward pass)

### 📊 Page 5 : Évaluation

- 📈 Résumé du modèle
- 📊 Accuracy et métriques
- 🎯 Classification report
- 🔍 Analyse des résultats

### 🎯 Page 6 : Prédiction en Temps Réel

- 📝 Champ de texte pour saisir un avis
- 📚 Exemples prédéfinis
- 🚀 Analyse instantanée
- 📊 Visualisation du résultat
- 📈 Détails techniques de la prédiction

---

## 🧠 Explications Techniques {#explications}

### Pourquoi LSTM ?

#### 🔗 Mémoire Long Terme
Les LSTM peuvent capturer les dépendances **à long terme** dans les séquences, contrairement aux RNN simples qui souffrent du problème de gradient qui disparaît.

#### ⏰ Ordre Séquentiel
Le texte est une séquence naturelle. Les LSTM traitent les données dans l'ordre et peuvent apprendre les relations entre les mots distants.

#### 📈 Performance NLP
Les LSTM et leurs variantes sont l'état de l'art pour les tâches de traitement du langage naturel (avant les Transformers).

### Pipeline de Traitement

```
1. TEXTE BRUT
   ↓
2. NETTOYAGE
   - Supprimer HTML/URLs
   - Convertir en minuscules
   - Supprimer ponctuation
   - Supprimer stopwords
   ↓
3. TOKENIZATION
   - Convertir en séquence d'indices
   ↓
4. PADDING
   - Égaliser à 200 tokens
   ↓
5. EMBEDDING
   - Convertir indices → vecteurs 128D
   ↓
6. LSTM
   - Traiter la séquence
   ↓
7. CLASSIFICATION
   - Prédire le sentiment
```

### Interprétation des Résultats

**Score de sortie (sigmoid) :**
- $score \in [0, 1]$
- Si $score > 0.5$ → **Sentiment Positif** ✅
- Si $score < 0.5$ → **Sentiment Négatif** ❌
- Confiance = $\max(score, 1-score)$

**Exemple :**
- Score = 0.92 → **Positif** (92% de confiance)
- Score = 0.15 → **Négatif** (85% de confiance)

---

## 📚 Dataset IMDB

### Statistiques

| Métrique | Valeur |
|----------|--------|
| **Nombre d'avis** | ~50,000 |
| **Sentiment positif** | ~25,000 (50%) |
| **Sentiment négatif** | ~25,000 (50%) |
| **Longueur moyenne** | ~250 mots |
| **Vocabulaire** | ~89,527 mots uniques |

### Colonnes

```python
{
    'review': str,      # Texte de l'avis
    'sentiment': str    # 'positive' ou 'negative'
}
```

---

## 🎨 Interface Utilisateur

L'application Streamlit offre :

✨ **Design moderne et réactif**
- Navigation latérale intuitive
- Graphiques interactifs matplotlib/seaborn
- Affichage réactif des résultats

📊 **Visualisations avancées**
- Histogrammes de distribution
- Graphiques en camembert
- Courbes d'entraînement (à venir)
- Matrices de confusion (à venir)

🎯 **Prédiction interactive**
- Saisie de texte libre
- Exemples prédéfinis
- Résultats visuels en temps réel

---

## 🔍 Troubleshooting

### ❌ Le modèle ne charge pas

**Solution :**
```bash
python train_model.py
```

Assurez-vous que les fichiers suivants existent :
- `lstm_model.h5`
- `tokenizer.pkl`

### ❌ Erreur d'import (tensorflow, keras)

**Solution :**
```bash
pip install --upgrade tensorflow
```

### ❌ Erreur NLTK

**Solution :**
```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

### ❌ La page Streamlit ne charge pas

**Solution :**
```bash
streamlit run app.py --logger.level=debug
```

---

## 🚀 Améliorations Futures

- [ ] Courbes d'entraînement (loss, accuracy)
- [ ] Matrice de confusion
- [ ] Analyse d'erreurs détaillée
- [ ] Modèles pré-entraînés (BERT, DistilBERT)
- [ ] Fine-tuning sur pré-entraînement
- [ ] Métriques avancées (F1-score, ROC-AUC)
- [ ] Gestion des phrases longues (séquences variables)
- [ ] Explainability (LIME, SHAP)

---

## 📝 Licence

Ce projet est fourni à titre éducatif.

---

## 👤 Auteur

**Développeur :** GitHub Copilot
**Type :** Mini-projet académique - Master Data Science
**Date :** Décembre 2024

---

## 📞 Support

Pour toute question ou problème :
1. Vérifiez le fichier README
2. Consultez les commentaires du code
3. Lancez les scripts avec `--verbose` ou `--debug`

---

## 🎓 Compétences Acquises

Après ce projet, vous maîtriserez :

✅ **NLP**
- Tokenization et padding
- Nettoyage de texte
- Représentation vectorielle

✅ **Deep Learning**
- Architecture LSTM
- Régularisation (Dropout)
- Loss functions et optimizers

✅ **Keras/TensorFlow**
- Construction de modèles séquentiels
- Entraînement et validation
- Sauvegarde/chargement de modèles

✅ **Streamlit**
- Création d'interfaces web
- Visualization de données
- Interaction utilisateur

✅ **Data Science**
- Prétraitement
- Évaluation de modèles
- Interprétabilité

---

**✨ Bon coding ! 🚀**
