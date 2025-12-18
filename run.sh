#!/bin/bash
# Script de lancement pour Linux/Mac
# =====================================

clear
echo ""
echo "========================================"
echo "  ANALYSE DE SENTIMENTS IMDB - LSTM"
echo "========================================"
echo ""

# Vérifier si l'environnement virtuel existe
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activer l'environnement virtuel
source venv/bin/activate

# Installer les dépendances
echo "Installing dependencies..."
pip install -q -r requirements.txt

# Télécharger les ressources NLTK
echo "Downloading NLTK resources..."
python -c "import nltk; nltk.download('stopwords', quiet=True); nltk.download('punkt', quiet=True)"

# Vérifier si le modèle existe
if [ ! -f "lstm_model.h5" ]; then
    echo ""
    echo "========================================"
    echo "   ENTRAÎNEMENT DU MODÈLE"
    echo "========================================"
    echo ""
    echo "Training model (this may take a few minutes)..."
    python train_model.py
fi

# Lancer Streamlit
echo ""
echo "========================================"
echo "   LANCEMENT DE L'APPLICATION"
echo "========================================"
echo ""
echo "Streamlit application is starting..."
echo "Open http://localhost:8501 in your browser"
echo ""
streamlit run app.py
