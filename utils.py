import numpy as np
import pickle
import re
from nltk.corpus import stopwords
import nltk
from sklearn.preprocessing import LabelEncoder

# Télécharger les ressources NLTK
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)


# Importer IMDBPreprocessor depuis train_model.py
from train_model import IMDBPreprocessor


class TextPreprocessor:
    """
    Classe pour nettoyer et préparer le texte pour la prédiction.
    """
    
    def __init__(self, tokenizer=None, max_length=200):
        """
        Initialiser le préprocesseur.
        
        Args:
            tokenizer: Tokenizer keras pré-entraîné
            max_length: Longueur des séquences
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stop_words = set(stopwords.words('english'))
    
    def clean_text(self, text):
        """
        Nettoyer le texte pour la prédiction.
        
        Args:
            text (str): Texte brut
            
        Returns:
            str: Texte nettoyé
        """
        # Convertir en minuscules
        text = str(text).lower()
        
        # Supprimer les balises HTML
        text = re.sub(r'<.*?>', '', text)
        
        # Supprimer les URLs
        text = re.sub(r'http\S+', '', text)
        
        # Supprimer la ponctuation et caractères spéciaux
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Supprimer les espaces multiples
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Supprimer les stopwords
        words = text.split()
        text = ' '.join([word for word in words if word not in self.stop_words])
        
        return text
    
    def prepare_sequence(self, text):
        """
        Préparer une séquence de texte pour la prédiction.
        
        Args:
            text (str): Texte nettoyé
            
        Returns:
            np.array: Séquence paddée
        """
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        
        sequence = self.tokenizer.texts_to_sequences([text])
        padded = pad_sequences(sequence, maxlen=self.max_length, padding='post', truncating='post')
        
        return padded


def load_model_and_tokenizer(model_path='lstm_model.h5', tokenizer_path='tokenizer.pkl', preprocessor_path='preprocessor.pkl'):
    """
    Charger le modèle, le tokenizer ET le préprocesseur sauvegardés.
    
    CRUCIAL: Utiliser le MÊME préprocesseur d'entraînement pour garantir la cohérence!
    
    Args:
        model_path (str): Chemin du modèle Keras
        tokenizer_path (str): Chemin du tokenizer
        preprocessor_path (str): Chemin du préprocesseur (IMPORTANT!)
        
    Returns:
        model, tokenizer, preprocessor
    """
    from tensorflow.keras.models import load_model
    
    # Charger le modèle
    model = load_model(model_path)
    
    # Charger le tokenizer
    with open(tokenizer_path, 'rb') as f:
        tokenizer = pickle.load(f)
    
    # Charger le préprocesseur (garantit prétraitement identique)
    try:
        with open(preprocessor_path, 'rb') as f:
            preprocessor = pickle.load(f)
    except FileNotFoundError:
        print("WARNING: preprocessor.pkl non trouvé, création d'une nouvelle instance")
        preprocessor = None
    
    return model, tokenizer, preprocessor


def predict_sentiment(model, preprocessor, text):
    """
    Prédire le sentiment d'un texte avec interprétation correcte de la confiance.
    
    EXPLICATION DÉTAILLÉE:
    
    1. MODÈLE
       - Architecture: Embedding → LSTM → Dense → Sigmoid
       - Sortie: p ∈ [0, 1] = P(sentiment positif)
    
    2. CLASSIFICATION
       - p > 0.5 → Sentiment POSITIF
       - p < 0.5 → Sentiment NÉGATIF
       - p = 0.5 → Totalement indécis
    
    3. CONFIANCE (IMPORTANT!)
       - Confiance = max(p, 1-p) = P(classe prédite)
       - Exemple 1: p = 0.9  → Positif avec 90% de confiance
       - Exemple 2: p = 0.51 → Positif avec 51% de confiance (TRÈS INDÉCIS!)
       - Exemple 3: p = 0.1  → Négatif avec 90% de confiance
    
    4. SI CONFIANCE BASSE (< 60%)
       → Le modèle doute énormément
       → Les scores 0.50-0.60 indiquent:
          a) Entrée ambiguë pour le modèle
          b) Modèle mal entraîné ou données insuffisantes
          c) Texte contient mots à la fois positifs et négatifs
    
    Args:
        model: Modèle LSTM Keras
        preprocessor: IMDBPreprocessor (DOIT être le même qu'entraînement)
        text (str): Texte brut à analyser
        
    Returns:
        dict: {
            'sentiment': str,           # 'Positif ✅' ou 'Négatif ❌'
            'confidence': float,        # [0, 1] - confiance du modèle
            'score': float,             # [0, 1] - probabilité brute
            'cleaned_text': str,        # Texte après prétraitement
        }
    """
    # 1. NETTOYER LE TEXTE (CRUCIAL: utiliser le préprocesseur d'entraînement)
    cleaned_text = preprocessor.clean_text(text)
    
    if not cleaned_text or len(cleaned_text.strip()) == 0:
        return {'error': 'Texte vide après nettoyage. Essayez avec plus de mots.'}
    
    # 2. PRÉPARER LA SÉQUENCE (tokenizer d'entraînement)
    sequence = preprocessor.prepare_sequence(cleaned_text)
    
    # 3. PRÉDIRE (sortie sigmoid ∈ [0,1])
    prediction = model.predict(sequence, verbose=0)[0][0]
    
    # 4. CLASSIFIER
    is_positive = prediction > 0.5
    sentiment = 'Positif ✅' if is_positive else 'Négatif ❌'
    
    # 5. CONFIANCE CORRECTE = probabilité de la classe prédite
    confidence = max(prediction, 1.0 - prediction)
    
    # ⚠️  DIAGNOSTIC: Si confiance < 0.6, le modèle est indécis
    if confidence < 0.6:
        status = "[INDÉCIS]"
    elif confidence < 0.8:
        status = "[MODÉRÉ]"
    else:
        status = "[CONFIANT]"
    
    return {
        'sentiment': sentiment,
        'confidence': float(confidence),
        'score': float(prediction),           # Score brut pour affichage/diagnostic
        'cleaned_text': cleaned_text,
        'certainty_status': status            # Pour diagnostic
    }
