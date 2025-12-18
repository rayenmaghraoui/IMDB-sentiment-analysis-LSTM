@echo off
REM Script de lancement pour Windows
REM ====================================

cls
echo.
echo ========================================
echo   ANALYSE DE SENTIMENTS IMDB - LSTM
echo ========================================
echo.

REM Vérifier si l'environnement virtuel existe
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activer l'environnement virtuel
call venv\Scripts\activate.bat

REM Installer les dépendances
echo Installing dependencies...
pip install -q -r requirements.txt

REM Télécharger les ressources NLTK
echo Downloading NLTK resources...
python -c "import nltk; nltk.download('stopwords', quiet=True); nltk.download('punkt', quiet=True)"

REM Vérifier si le modèle existe
if not exist "lstm_model.h5" (
    echo.
    echo ========================================
    echo   ENTRAÎNEMENT DU MODÈLE
    echo ========================================
    echo.
    echo Training model (this may take a few minutes)...
    python train_model.py
)

REM Lancer Streamlit
echo.
echo ========================================
echo   LANCEMENT DE L'APPLICATION
echo ========================================
echo.
echo Streamlit application is starting...
echo Open http://localhost:8501 in your browser
echo.
streamlit run app.py

pause
