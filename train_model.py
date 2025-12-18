# Script de prétraitement et d'entraînement du modèle LSTM
# =========================================================

import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re
import pickle
import warnings
warnings.filterwarnings('ignore')

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Télécharger les ressources NLTK nécessaires
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

class IMDBPreprocessor:
    """
    Classe pour le prétraitement des avis IMDB.
    """
    
    def __init__(self, max_features=5000, max_length=200):
        """
        Initialiser le préprocesseur.
        
        Args:
            max_features (int): Nombre maximal de mots dans le vocabulaire
            max_length (int): Longueur maximale des séquences après padding
        """
        self.max_features = max_features
        self.max_length = max_length
        self.tokenizer = None
        self.label_encoder = LabelEncoder()
        self.stop_words = set(stopwords.words('english'))
        
    def clean_text(self, text):
        """
        Nettoyer le texte : supprimer HTML, ponctuation, minuscules, stopwords.
        
        Args:
            text (str): Texte à nettoyer
            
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
    
    def preprocess(self, df):
        """
        Prétraiter l'ensemble du dataset.
        
        Args:
            df (pd.DataFrame): DataFrame contenant 'review' et 'sentiment'
            
        Returns:
            X (np.array): Séquences paddées
            y (np.array): Labels encodés
            tokenizer: Tokenizer pour la prédiction future
        """
        print("🔄 Nettoyage du texte...")
        df['review'] = df['review'].apply(self.clean_text)
        
        print("🔤 Tokenization...")
        self.tokenizer = Tokenizer(num_words=self.max_features, oov_token='<OOV>')
        self.tokenizer.fit_on_texts(df['review'])
        
        sequences = self.tokenizer.texts_to_sequences(df['review'])
        X = pad_sequences(sequences, maxlen=self.max_length, padding='post', truncating='post')
        
        print("🏷️  Encodage des labels...")
        y = self.label_encoder.fit_transform(df['sentiment'])
        
        print(f"✅ Prétraitement terminé: X.shape={X.shape}, y.shape={y.shape}")
        
        return X, y, self.tokenizer
    
    def prepare_sequence(self, text):
        """
        Préparer une séquence de texte pour la prédiction.
        
        Args:
            text (str): Texte nettoyé
            
        Returns:
            np.array: Séquence paddée prête pour le modèle
        """
        sequence = self.tokenizer.texts_to_sequences([text])
        padded = pad_sequences(sequence, maxlen=self.max_length, padding='post', truncating='post')
        return padded


class LSTMSentimentModel:
    """
    Classe pour créer et entraîner le modèle LSTM.
    """
    
    def __init__(self, vocab_size=5000, embedding_dim=128, max_length=200):
        """
        Initialiser le modèle LSTM.
        
        Args:
            vocab_size (int): Taille du vocabulaire
            embedding_dim (int): Dimension de l'embedding
            max_length (int): Longueur des séquences
        """
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        self.model = None
        self.history = None
        
    def build_model(self):
        """
        Construire l'architecture du modèle LSTM.
        
        Architecture:
        - Embedding layer: convertir les indices en vecteurs denses
        - LSTM layer: capturer les dépendances temporelles
        - Dropout: régularisation
        - Dense layer: classification binaire
        """
        self.model = Sequential([
            # Couche d'embedding : convertir indices en vecteurs (vocab_size -> embedding_dim)
            Embedding(input_dim=self.vocab_size, 
                     output_dim=self.embedding_dim,
                     input_length=self.max_length),
            
            # Couche LSTM : 64 unités pour capturer les patterns séquentiels
            LSTM(units=64, return_sequences=True),
            
            # Dropout : éviter l'overfitting (50% des neurones désactivés)
            Dropout(0.2),
            
            # Deuxième LSTM pour mieux capturer les patterns
            LSTM(units=32),
            
            # Dropout
            Dropout(0.2),
            
            # Couche Dense : réduction de dimensionnalité (16 neurones)
            Dense(16, activation='relu'),
            
            # Couche de sortie : classification binaire (sigmoid pour [0,1])
            Dense(1, activation='sigmoid')
        ])
        
        # Compiler le modèle
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        print("✅ Modèle LSTM construit avec succès!")
        self.model.summary()
        
    def train(self, X_train, y_train, X_val, y_val, epochs=15, batch_size=32):
        """
        Entraîner le modèle avec Early Stopping et Learning Rate Reduction.
        
        Args:
            X_train (np.array): Données d'entraînement
            y_train (np.array): Labels d'entraînement
            X_val (np.array): Données de validation
            y_val (np.array): Labels de validation
            epochs (int): Nombre d'epochs
            batch_size (int): Taille du batch
        """
        print("🚀 Entraînement du modèle...")
        
        # Early Stopping : arrêter si la validation accuracy n'améliore pas après 3 epochs
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True,
            verbose=1
        )
        
        # Réduire le learning rate si le modèle stagne
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=0.00001,
            verbose=1
        )
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )
        
        print("✅ Entraînement terminé!")
        
    def evaluate(self, X_test, y_test):
        """
        Évaluer le modèle.
        
        Args:
            X_test (np.array): Données de test
            y_test (np.array): Labels de test
            
        Returns:
            loss, accuracy
        """
        loss, accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        print(f"📊 Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")
        return loss, accuracy
    
    def predict(self, X):
        """
        Faire des prédictions.
        
        Args:
            X (np.array): Données à prédire
            
        Returns:
            np.array: Probabilités
        """
        return self.model.predict(X, verbose=0)
    
    def save(self, model_path):
        """Sauvegarder le modèle."""
        self.model.save(model_path)
        print(f"✅ Modèle sauvegardé: {model_path}")


def train_pipeline(csv_path, model_path='lstm_model.h5', tokenizer_path='tokenizer.pkl'):
    """
    Pipeline complet d'entraînement.
    
    Args:
        csv_path (str): Chemin du fichier CSV IMDB
        model_path (str): Chemin de sauvegarde du modèle
        tokenizer_path (str): Chemin de sauvegarde du tokenizer
    """
    print("\n" + "="*60)
    print("🎯 PIPELINE DE PRÉTRAITEMENT ET ENTRAÎNEMENT LSTM")
    print("="*60 + "\n")
    
    # 1. Charger les données
    print("📂 Chargement du dataset...")
    df = pd.read_csv(csv_path)
    print(f"✅ Dataset chargé: {df.shape[0]} avis")
    print(f"   Distribution des sentiments:")
    print(df['sentiment'].value_counts())
    
    # 2. Prétraitement
    preprocessor = IMDBPreprocessor(max_features=5000, max_length=200)
    X, y, tokenizer = preprocessor.preprocess(df)
    
    # 3. Diviser en train/val/test
    print("\n📊 Division des données...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"   Train: {X_train.shape[0]}")
    print(f"   Val:   {X_val.shape[0]}")
    print(f"   Test:  {X_test.shape[0]}")
    
    # 4. Construire et entraîner le modèle
    print("\n" + "="*60)
    lstm_model = LSTMSentimentModel(vocab_size=5001, embedding_dim=128, max_length=200)
    lstm_model.build_model()
    lstm_model.train(X_train, y_train, X_val, y_val, epochs=15, batch_size=32)
    
    # 5. Évaluer
    print("\n" + "="*60)
    print("📊 ÉVALUATION")
    print("="*60)
    lstm_model.evaluate(X_test, y_test)
    
    # 6. Sauvegarder
    print("\n" + "="*60)
    print("💾 SAUVEGARDE")
    print("="*60)
    lstm_model.save(model_path)
    
    # Sauvegarder le tokenizer
    with open(tokenizer_path, 'wb') as f:
        pickle.dump(tokenizer, f)
    print(f"✅ Tokenizer sauvegardé: {tokenizer_path}")
    
    # Sauvegarder le préprocesseur (IMPORTANT pour cohérence entraînement-prédiction)
    preprocessor_path = 'preprocessor.pkl'
    with open(preprocessor_path, 'wb') as f:
        pickle.dump(preprocessor, f)
    print(f"✅ Préprocesseur sauvegardé: {preprocessor_path}")
    
    print("\n" + "="*60)
    print("✅ PIPELINE TERMINÉ AVEC SUCCÈS!")
    print("="*60 + "\n")
    
    return lstm_model, preprocessor, tokenizer, (X_train, X_val, X_test, y_train, y_val, y_test)


if __name__ == "__main__":
    csv_path = r"C:\Users\rayen\Desktop\LSTM\IMDB Dataset.csv"
    model, preprocessor, tokenizer, data = train_pipeline(csv_path)
