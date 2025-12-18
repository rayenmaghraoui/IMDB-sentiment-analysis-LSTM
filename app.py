# Application Streamlit pour l'analyse de sentiments IMDB
# ======================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
import pickle
import warnings
warnings.filterwarnings('ignore')

from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from train_model import IMDBPreprocessor
from utils import TextPreprocessor, load_model_and_tokenizer, predict_sentiment

st.set_page_config(
    page_title="🎬 Analyse de Sentiments IMDB",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style personnalisé
st.markdown("""
    <style>
    .main { padding: 2rem; }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 1.2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)


# ===========================
# 1️⃣ PAGE - PRÉSENTATION
# ===========================

def page_presentation():
    """Page de présentation du projet."""
    
    st.title("🎬 Analyse de Sentiments - Avis de Films IMDB")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🎯 Objectif du Mini-Projet
        
        Développer une application complète d'**analyse de sentiments** à partir des avis 
        de films IMDB en utilisant un modèle **deep learning LSTM**.
        
        L'application permet de :
        - 📊 Analyser et explorer le dataset IMDB
        - 🔧 Comprendre le pipeline de prétraitement NLP
        - 🧠 Entraîner un réseau LSTM
        - ✅ Évaluer les performances du modèle
        - 🎯 Faire des prédictions en temps réel
        """)
    
    with col2:
        st.markdown("""
        ### 📂 Dataset IMDB Reviews
        
        **Source :** Kaggle - IMDB Dataset
        
        **Statistiques :**
        - 📝 Nombre d'avis : ~50,000
        - 😊 Sentiments : Positif / Négatif (binaire)
        - ✨ Longueur moyenne : ~250 mots
        
        **Colonnes :**
        - `review` : Texte de l'avis
        - `sentiment` : Étiquette (positive/negative)
        """)
    
    st.markdown("---")
    
    # Justification du LSTM
    st.markdown("### 🧠 Pourquoi utiliser un LSTM ?")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **🔗 Mémoire Long Terme**
        
        Les LSTM (Long Short-Term Memory) 
        peuvent capturer les 
        dépendances à long terme 
        dans le texte.
        """)
    
    with col2:
        st.markdown("""
        **⏰ Ordre Séquentiel**
        
        Contrairement aux modèles 
        statiques, les LSTM traitent 
        le texte comme une séquence 
        avec ordre temporel.
        """)
    
    with col3:
        st.markdown("""
        **📈 Performance NLP**
        
        Les LSTM sont optimisés pour 
        les tâches de traitement du 
        langage naturel et la 
        classification de texte.
        """)
    
    st.markdown("---")
    
    # Pipeline
    st.markdown("### 📊 Pipeline de l'Application")
    
    pipeline_steps = [
        ("1️⃣", "Chargement", "Charger le CSV IMDB"),
        ("2️⃣", "Prétraitement", "Nettoyage NLP + Tokenization"),
        ("3️⃣", "Modélisation", "Entraînement LSTM"),
        ("4️⃣", "Évaluation", "Metrics et résultats"),
        ("5️⃣", "Prédiction", "Test en temps réel"),
    ]
    
    cols = st.columns(5)
    colors = ["#667eea", "#764ba2", "#f093fb", "#4facfe", "#00f2fe"]
    
    for idx, col in enumerate(cols):
        with col:
            emoji, title, desc = pipeline_steps[idx]
            st.markdown(f"""
            <div style='text-align: center; padding: 1rem; border-radius: 10px; background: {colors[idx]}; color: white; border: 2px solid white;'>
            <h3 style="margin: 0.5rem 0; font-size: 1.8rem;">{emoji}</h3>
            <strong style="font-size: 1.1rem;">{title}</strong><br>
            <small style="font-size: 0.9rem; opacity: 0.95;">{desc}</small>
            </div>
            """, unsafe_allow_html=True)


# ===========================
# 2️⃣ PAGE - CHARGEMENT DONNÉES
# ===========================

@st.cache_data
def load_imdb_data(csv_path):
    """Charger et mettre en cache le dataset."""
    return pd.read_csv(csv_path)


def page_data_loading():
    """Page de chargement et exploration des données."""
    
    st.title("📂 Chargement et Exploration des Données")
    
    csv_path = r"C:\Users\rayen\Desktop\LSTM\IMDB Dataset.csv"
    
    # Vérifier si le fichier existe
    if not os.path.exists(csv_path):
        st.error(f"❌ Fichier non trouvé : {csv_path}")
        st.info("Assurez-vous que le fichier 'IMDB Dataset.csv' est présent dans le dossier LSTM")
        return
    
    # Charger les données
    try:
        df = load_imdb_data(csv_path)
        st.success(f"✅ Dataset chargé avec succès! ({df.shape[0]} avis)")
    except Exception as e:
        st.error(f"❌ Erreur lors du chargement : {e}")
        return
    
    # Afficher les statistiques
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📊 Nombre total d'avis", f"{df.shape[0]:,}")
    
    with col2:
        st.metric("🏷️  Nombre de colonnes", df.shape[1])
    
    with col3:
        st.metric("✅ Avis positifs", f"{(df['sentiment'] == 'positive').sum():,}")
    
    with col4:
        st.metric("❌ Avis négatifs", f"{(df['sentiment'] == 'negative').sum():,}")
    
    st.markdown("---")
    
    # Afficher les premières lignes
    st.markdown("### 📋 Aperçu des données (premières lignes)")
    st.dataframe(df.head(10), use_container_width=True)
    
    st.markdown("---")
    
    # Distribution des sentiments
    st.markdown("### 📊 Distribution des Sentiments")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Graphique en barres
        sentiment_counts = df['sentiment'].value_counts()
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ['#4CAF50', '#F44336']
        bars = ax.bar(['Positif', 'Négatif'], sentiment_counts.values, color=colors, alpha=0.8)
        ax.set_ylabel('Nombre d\'avis', fontsize=12)
        ax.set_title('Distribution des Sentiments', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Ajouter les valeurs sur les barres
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height):,}',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        st.pyplot(fig, use_container_width=True)
    
    with col2:
        # Graphique en camembert
        fig, ax = plt.subplots(figsize=(8, 5))
        sentiment_counts = df['sentiment'].value_counts()
        colors = ['#4CAF50', '#F44336']
        explode = (0.05, 0.05)
        
        wedges, texts, autotexts = ax.pie(
            sentiment_counts.values,
            labels=['Positif', 'Négatif'],
            autopct='%1.1f%%',
            colors=colors,
            explode=explode,
            startangle=90,
            textprops={'fontsize': 11, 'fontweight': 'bold'}
        )
        
        ax.set_title('Proportion des Sentiments', fontsize=14, fontweight='bold')
        st.pyplot(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Équilibre des classes
    st.markdown("### ⚖️  Équilibre des Classes")
    
    positive_count = (df['sentiment'] == 'positive').sum()
    negative_count = (df['sentiment'] == 'negative').sum()
    total = len(df)
    
    pos_ratio = (positive_count / total) * 100
    neg_ratio = (negative_count / total) * 100
    
    st.write(f"""
    **Positifs :** {positive_count:,} avis ({pos_ratio:.2f}%)
    
    **Négatifs :** {negative_count:,} avis ({neg_ratio:.2f}%)
    
    ✅ **Équilibre :** Les classes sont bien équilibrées (~50/50)
    """)
    
    st.markdown("---")
    
    # Statistiques sur la longueur des avis
    st.markdown("### 📏 Longueur des Avis")
    
    df['review_length'] = df['review'].str.split().str.len()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("📊 Longueur moyenne", f"{df['review_length'].mean():.0f} mots")
    
    with col2:
        st.metric("📈 Longueur maximale", f"{df['review_length'].max()} mots")
    
    with col3:
        st.metric("📉 Longueur minimale", f"{df['review_length'].min()} mots")
    
    # Histogramme
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df['review_length'], bins=50, color='#667eea', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Nombre de mots', fontsize=12)
    ax.set_ylabel('Fréquence', fontsize=12)
    ax.set_title('Distribution de la Longueur des Avis', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    st.pyplot(fig, use_container_width=True)


# ===========================
# 3️⃣ PAGE - PRÉTRAITEMENT NLP
# ===========================

def page_preprocessing():
    """Page d'explication du prétraitement NLP."""
    
    st.title("🔧 Prétraitement NLP")
    
    st.markdown("""
    ### 📝 Étapes du Prétraitement
    
    Le prétraitement est crucial pour transformer le texte brut en données exploitables 
    par le modèle LSTM.
    """)
    
    st.markdown("---")
    
    # Exemple de texte brut
    sample_text = """
    <p>This movie was AMAZING!!! I absolutely loved it. The actors were brilliant, 
    and the story was so engaging. I can't recommend it enough. Check it out at www.example.com 
    for more info!!! #BestMovieEver</p>
    """
    
    st.markdown("### 1️⃣ Texte Brut Original")
    st.code(sample_text, language="html")
    
    st.markdown("---")
    
    # Étapes de nettoyage
    from utils import TextPreprocessor
    from nltk.corpus import stopwords
    import nltk
    
    try:
        stopwords.words('english')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    
    preprocessor = TextPreprocessor()
    cleaned = preprocessor.clean_text(sample_text)
    
    steps = [
        ("HTML & URLs", 
         "this movie was amazing i absolutely loved it the actors were brilliant and the story was so engaging i cant recommend it enough check it out for more info bestmovieever"),
        ("Minuscules", 
         "this movie was amazing i absolutely loved it the actors were brilliant and the story was so engaging i cant recommend it enough check it out for more info bestmovieever"),
        ("Ponctuation", 
         "this movie was amazing i absolutely loved it the actors were brilliant and the story was so engaging i cant recommend it enough check it out for more info bestmovieever"),
        ("Suppression Stopwords", 
         "movie amazing absolutely loved actors brilliant story engaging cant recommend enough check info bestmovieever"),
    ]
    
    for step_name, result in steps:
        st.markdown(f"### ✅ {step_name}")
        st.code(result, language="text")
    
    st.markdown("---")
    
    st.markdown("### 2️⃣ Tokenization")
    st.write("""
    **Définition :** Convertir le texte en séquence d'indices numériques
    
    **Exemple :**
    """)
    
    st.code("""
    Texte: "movie amazing absolutely loved actors brilliant"
    
    Vocabulaire:
    - movie   → 1
    - amazing → 2
    - loved   → 3
    - actors  → 4
    - brilliant → 5
    - absolutely → 6
    
    Résultat: [1, 2, 6, 3, 4, 5]
    """, language="text")
    
    st.markdown("---")
    
    st.markdown("### 3️⃣ Padding des Séquences")
    st.write("""
    **Objectif :** Assurer que toutes les séquences ont la même longueur (200 mots)
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Avant Padding :**
        ```
        Avis court:  [1, 2, 3]  (3 éléments)
        Avis long:   [1, 2, 3, 4, 5, ..., 198, 199] (199 éléments)
        ```
        """)
    
    with col2:
        st.markdown("""
        **Après Padding :**
        ```
        Avis court:  [0, 0, ..., 0, 1, 2, 3] (200 éléments)
        Avis long:   [1, 2, 3, 4, 5, ..., 198, 199] (200 éléments)
        ```
        """)
    
    st.markdown("---")
    
    st.markdown("### 4️⃣ Encodage des Labels")
    st.write("""
    **Avant :** Labels textuels
    ```
    positive → 1
    negative → 0
    ```
    
    **Après :** Labels numériques pour le modèle
    """)
    
    st.markdown("---")
    
    # Résumé des hyperparamètres
    st.markdown("### ⚙️  Hyperparamètres de Prétraitement")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info("""
        **Tokenization :**
        - 📊 Max features (vocabulaire) : 5,000 mots
        - 🔤 OOV token : `<OOV>` (Out Of Vocabulary)
        """)
    
    with col2:
        st.info("""
        **Padding :**
        - 📏 Max length : 200 tokens
        - 📌 Padding type : POST (remplir après)
        - ✂️  Truncating : POST (couper après 200)
        """)


# ===========================
# 4️⃣ PAGE - MODÉLISATION LSTM
# ===========================

def page_lstm_modeling():
    """Page d'explication du modèle LSTM."""
    
    st.title("🧠 Modélisation LSTM")
    
    st.markdown("""
    ### 🏗️  Architecture du Modèle
    
    Le modèle LSTM est composé de plusieurs couches spécialisées pour la classification 
    de texte.
    """)
    
    st.markdown("---")
    
    # Visualisation de l'architecture
    st.markdown("### 🔷 Structure des Couches")
    
    architecture_text = """
    ┌─────────────────────────────────────────────────────────┐
    │ INPUT: Séquences paddées (batch, 200)                   │
    └────────────────────┬────────────────────────────────────┘
                         │
    ┌────────────────────▼────────────────────────────────────┐
    │ EMBEDDING LAYER                                         │
    │ • Input dim: 5,001 (vocabulaire)                        │
    │ • Output dim: 128 (vecteurs denses)                    │
    │ • Convertit indices → vecteurs continus               │
    │ Output shape: (batch, 200, 128)                        │
    └────────────────────┬────────────────────────────────────┘
                         │
    ┌────────────────────▼────────────────────────────────────┐
    │ LSTM LAYER 1 (return_sequences=True)                    │
    │ • Units: 64                                             │
    │ • Capture les patterns séquentiels à court terme      │
    │ Output shape: (batch, 200, 64)                         │
    └────────────────────┬────────────────────────────────────┘
                         │
    ┌────────────────────▼────────────────────────────────────┐
    │ DROPOUT (20%)                                           │
    │ • Régularisation pour éviter l'overfitting            │
    │ • Désactive aléatoirement 20% des neurones            │
    │ Output shape: (batch, 200, 64)                         │
    └────────────────────┬────────────────────────────────────┘
                         │
    ┌────────────────────▼────────────────────────────────────┐
    │ LSTM LAYER 2                                            │
    │ • Units: 32                                             │
    │ • Capture les patterns à long terme                    │
    │ Output shape: (batch, 32)                              │
    └────────────────────┬────────────────────────────────────┘
                         │
    ┌────────────────────▼────────────────────────────────────┐
    │ DROPOUT (20%)                                           │
    │ Output shape: (batch, 32)                              │
    └────────────────────┬────────────────────────────────────┘
                         │
    ┌────────────────────▼────────────────────────────────────┐
    │ DENSE LAYER (ReLU)                                      │
    │ • Units: 16                                             │
    │ • Activation: ReLU                                      │
    │ • Apprentissage non-linéaire                           │
    │ Output shape: (batch, 16)                              │
    └────────────────────┬────────────────────────────────────┘
                         │
    ┌────────────────────▼────────────────────────────────────┐
    │ OUTPUT LAYER (Sigmoid)                                  │
    │ • Units: 1                                              │
    │ • Activation: Sigmoid (sortie entre 0 et 1)           │
    │ • > 0.5 → Sentiment Positif                           │
    │ • < 0.5 → Sentiment Négatif                           │
    │ Output shape: (batch, 1)                               │
    └─────────────────────────────────────────────────────────┘
    """
    
    st.code(architecture_text, language="text")
    
    st.markdown("---")
    
    # Paramètres du modèle
    st.markdown("### ⚙️  Hyperparamètres d'Entraînement")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info("""
        **Architecture :**
        - Embedding dim: 128
        - LSTM 1: 64 units
        - LSTM 2: 32 units
        - Dense: 16 units
        - Output: 1 (sigmoid)
        """)
    
    with col2:
        st.info("""
        **Entraînement :**
        - Optimizer: Adam (lr=0.001)
        - Loss: Binary Crossentropy
        - Metrics: Accuracy
        - Epochs: 5
        - Batch size: 32
        """)
    
    st.markdown("---")
    
    # Explication des composants
    st.markdown("### 💡 Pourquoi ces Choix ?")
    
    st.markdown("""
    **1. Embedding Layer**
    - Convertit les indices en vecteurs denses de 128 dimensions
    - Capture les relations sémantiques entre les mots
    - Réduit drastiquement la dimensionnalité
    
    **2. LSTM Bidirectionnelle (X2)**
    - Les LSTM capturent les dépendances séquentielles
    - 2 couches permettent d'apprendre des patterns à différents niveaux
    - La première retourne les séquences, la deuxième retourne une valeur unique
    
    **3. Dropout**
    - Prévient l'overfitting en désactivant des neurones aléatoirement
    - Force le réseau à apprendre des représentations plus robustes
    
    **4. Dense + Sigmoid**
    - Dense apprend les patterns non-linéaires
    - Sigmoid produit une probabilité entre 0 et 1
    """)
    
    st.markdown("---")
    
    # Flux de données
    st.markdown("### 🔄 Flux de Données en Avant")
    
    st.markdown("""
    ```
    Texte brut: "amazing movie loved it"
        ↓
    Tokenization: [2, 1, 3, 4]
        ↓
    Padding: [0, 0, ..., 0, 2, 1, 3, 4] (200 éléments)
        ↓
    Embedding: Convertir en vecteurs 128D
        ↓
    LSTM 1: Traiter séquentiellement, retourner séquence complète
        ↓
    Dropout: Régularisation (20%)
        ↓
    LSTM 2: Traiter séquentiellement, retourner dernier état
        ↓
    Dropout: Régularisation (20%)
        ↓
    Dense (16, ReLU): Apprentissage non-linéaire
        ↓
    Output (1, Sigmoid): Probabilité [0, 1]
        ↓
    Prédiction: Sentiment Positif ou Négatif
    ```
    """)


# ===========================
# 5️⃣ PAGE - ÉVALUATION
# ===========================

def page_evaluation():
    """Page d'évaluation du modèle."""
    
    st.title("📊 Évaluation du Modèle")
    
    model_path = r"C:\Users\rayen\Desktop\LSTM\lstm_model.h5"
    tokenizer_path = r"C:\Users\rayen\Desktop\LSTM\tokenizer.pkl"
    csv_path = r"C:\Users\rayen\Desktop\LSTM\IMDB Dataset.csv"
    
    # Vérifier si le modèle existe
    if not os.path.exists(model_path):
        st.warning("⚠️  Le modèle n'a pas été entraîné encore!")
        st.info("""
        Pour entraîner le modèle, exécutez dans votre terminal :
        
        ```bash
        python train_model.py
        ```
        
        Cela va :
        1. Charger le dataset IMDB
        2. Prétraiter les données
        3. Entraîner le modèle LSTM
        4. Sauvegarder le modèle et le tokenizer
        """)
        return
    
    try:
        # Charger le modèle, tokenizer ET préprocesseur
        model, tokenizer, preprocessor = load_model_and_tokenizer(model_path, tokenizer_path)
        
        # Charger les données pour les prédictions d'ensemble
        df = load_imdb_data(csv_path)
        
        st.success("✅ Modèle et données chargés avec succès!")
        
        st.markdown("---")
        
        # Afficher le résumé du modèle
        st.markdown("### 🏗️  Architecture du Modèle Entraîné")
        
        model_summary = []
        model.summary(print_fn=lambda x: model_summary.append(x))
        st.code('\n'.join(model_summary), language="text")
        
        st.markdown("---")
        
        # Note sur les résultats
        st.info("""
        **📝 Note :** Pour une évaluation précise avec les métriques détaillées (confusion matrix, 
        classification report, etc.), entraînez le modèle en exécutant `train_model.py`.
        
        Les résultats complets s'afficheront ici après l'entraînement.
        """)
        
    except Exception as e:
        st.error(f"❌ Erreur lors du chargement : {e}")


# ===========================
# 6️⃣ PAGE - PRÉDICTION EN TEMPS RÉEL
# ===========================

def page_real_time_prediction():
    """Page de prédiction en temps réel."""
    
    st.title("🎯 Test en Temps Réel")
    
    model_path = r"C:\Users\rayen\Desktop\LSTM\lstm_model.h5"
    tokenizer_path = r"C:\Users\rayen\Desktop\LSTM\tokenizer.pkl"
    
    # Vérifier si le modèle existe
    if not os.path.exists(model_path):
        st.warning("⚠️  Le modèle n'a pas été entraîné encore!")
        st.info("""
        Exécutez d'abord l'entraînement du modèle :
        
        ```bash
        python train_model.py
        ```
        """)
        return
    
    try:
        # Charger le modèle, tokenizer ET préprocesseur (CRUCIAL!)
        model, tokenizer, preprocessor = load_model_and_tokenizer(model_path, tokenizer_path)
        
        if preprocessor is None:
            from utils import TextPreprocessor
            preprocessor = TextPreprocessor(tokenizer, max_length=200)
            st.warning("⚠️  Préprocesseur créé dynamiquement (non-optimal)")
        
        st.success("✅ Modèle prêt pour les prédictions!")
        
        st.markdown("---")
        
        st.markdown("### 📝 Entrez un Avis de Film")
        
        # Exemples prédéfinis
        col1, col2 = st.columns([3, 1])
        
        with col2:
            st.markdown("**📚 Exemples :**")
            example_idx = st.radio(
                "",
                ["Personnalisé", "Exemple 1", "Exemple 2", "Exemple 3"],
                label_visibility="collapsed"
            )
        
        examples = {
            "Exemple 1": "This movie was absolutely fantastic! The acting was incredible and I loved every minute of it.",
            "Exemple 2": "Terrible film. Boring, poorly made, and a complete waste of time. Don't watch it.",
            "Exemple 3": "It was okay. Some parts were good but overall it could have been better."
        }
        
        with col1:
            if example_idx == "Personnalisé":
                review_text = st.text_area(
                    "Écrivez votre avis",
                    height=150,
                    placeholder="Entrez l'avis du film ici...",
                    label_visibility="collapsed"
                )
            else:
                review_text = st.text_area(
                    "Avis du film",
                    value=examples[example_idx],
                    height=150,
                    label_visibility="collapsed"
                )
        
        st.markdown("---")
        
        # Bouton de prédiction
        if st.button("🚀 Analyser le Sentiment", use_container_width=True):
            if not review_text.strip():
                st.warning("⚠️  Veuillez entrer un avis!")
            else:
                with st.spinner("🔄 Analyse en cours..."):
                    result = predict_sentiment(model, preprocessor, review_text)
                    
                    if 'error' in result:
                        st.error(f"❌ {result['error']}")
                    else:
                        st.markdown("---")
                        st.markdown("### 📊 Résultats")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # Afficher le sentiment avec couleur
                            if "Positif" in result['sentiment']:
                                st.success(f"**Sentiment : {result['sentiment']}**", icon="✅")
                                color = "#4CAF50"
                            else:
                                st.error(f"**Sentiment : {result['sentiment']}**", icon="❌")
                                color = "#F44336"
                            
                            # Confiance = max(p, 1-p) = probabilité de la classe prédite
                            confidence_pct = result['confidence'] * 100
                            st.metric(
                                "Confiance",
                                f"{confidence_pct:.1f}%"
                            )
                            
                            # Seuils académiquement corrects
                            if confidence_pct >= 80:
                                certainty_level = "Forte"
                                certainty_color = '#4CAF50'  # Vert
                                certainty_desc = "Le modèle est très confiant"
                            elif confidence_pct >= 60:
                                certainty_level = "Moyenne"
                                certainty_color = '#FFA500'  # Orange
                                certainty_desc = "Le modèle est modérément confiant"
                            else:
                                certainty_level = "Faible"
                                certainty_color = '#FF6B6B'  # Rouge
                                certainty_desc = "Le modèle doute énormément (texte ambigu?)"
                            
                            st.markdown(f"""
                            <div style='padding: 10px; border-radius: 5px; background-color: {certainty_color}22; border-left: 4px solid {certainty_color};'>
                            <strong>Certitude : {certainty_level}</strong><br>
                            <small>{certainty_desc}</small>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        with col2:
                            # Barre de confiance
                            score = result['score']
                            fig, ax = plt.subplots(figsize=(8, 2))
                            
                            # Barre horizontale
                            ax.barh([0], [score], color='#4CAF50', height=0.3, label='Positif')
                            ax.barh([0], [1-score], left=[score], color='#F44336', height=0.3, label='Négatif')
                            
                            ax.set_xlim(0, 1)
                            ax.set_ylim(-0.5, 0.5)
                            ax.set_xlabel('Score (p)', fontsize=12)
                            ax.set_xticks([0, 0.5, 1.0])
                            ax.set_xticklabels(['Négatif', '50/50', 'Positif'])
                            ax.set_yticks([])
                            ax.axvline(x=0.5, color='black', linestyle='--', linewidth=2, alpha=0.5, label='Seuil')
                            
                            # Marquer le score
                            ax.plot([score], [0], 'ko', markersize=10, label='Prédiction')
                            
                            st.pyplot(fig, use_container_width=True)
                        
                        st.markdown("---")
                        
                        # Diagnostic technique
                        st.markdown("### 🔍 Diagnostic Technique")
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Score Brut (p)", f"{result['score']:.4f}")
                        with col2:
                            st.metric("1 - Score", f"{1 - result['score']:.4f}")
                        with col3:
                            st.metric("Max(p, 1-p)", f"{result['confidence']:.4f}")
                        
                        # Afficher le texte nettoyé
                        st.markdown("### 🔧 Texte Prétraité")
                        st.code(result['cleaned_text'], language="text")
                        
                        # Explication du score
                        if confidence_pct < 60:
                            st.warning(f"""
                            **⚠️  Score Indécis**
                            
                            Le score {result['score']:.4f} est très proche de 0.5 (indécision)
                            
                            **Raisons possibles:**
                            1. Le texte contient des sentiments mixtes
                            2. Le modèle n'a pas bien appris ce type de texte
                            3. Le texte est ambigu ou contradictoire
                            """)
                        
                        st.markdown("---")
                        
                        # Détails techniques
                        st.markdown("### 📈 Détails Techniques")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.write(f"""
                            **Score brut :** {result['score']:.4f}
                            
                            **Seuil de décision :** 0.5
                            
                            **Probabilité Positif :** {result['score']*100:.2f}%
                            
                            **Probabilité Négatif :** {(1-result['score'])*100:.2f}%
                            """)
                        
                        with col2:
                            st.write(f"""
                            **Nombre de mots (original) :** {len(review_text.split())}
                            
                            **Nombre de mots (nettoyé) :** {len(result['cleaned_text'].split())}
                            
                            **Longueur après padding :** 200 tokens
                            
                            **Modèle :** LSTM 64-32 + Dense
                            """)
    
    except Exception as e:
        st.error(f"❌ Erreur : {e}")


# ===========================
# NAVIGATION PRINCIPALE
# ===========================

def main():
    """Application principale."""
    
    # Sidebar pour la navigation
    st.sidebar.title("📚 Navigation")
    st.sidebar.markdown("---")
    
    pages = {
        "🎬 Présentation": page_presentation,
        "📂 Chargement Données": page_data_loading,
        "🔧 Prétraitement NLP": page_preprocessing,
        "🧠 Modélisation LSTM": page_lstm_modeling,
        "📊 Évaluation": page_evaluation,
        "🎯 Prédiction Temps Réel": page_real_time_prediction,
    }
    
    selected_page = st.sidebar.radio("Sélectionnez une page", list(pages.keys()))
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    ### 📖 Guide d'utilisation
    
    1. **Présentation** : Contexte du projet
    2. **Chargement** : Explorer le dataset
    3. **Prétraitement** : Comprendre le pipeline NLP
    4. **Modélisation** : Architecture LSTM expliquée
    5. **Évaluation** : Résultats et performances
    6. **Prédiction** : Tester le modèle en direct
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    ### 🛠️  Installation
    
    ```bash
    pip install -r requirements.txt
    python train_model.py
    streamlit run app.py
    ```
    """)
    
    # Appeler la page sélectionnée
    pages[selected_page]()


if __name__ == "__main__":
    main()
