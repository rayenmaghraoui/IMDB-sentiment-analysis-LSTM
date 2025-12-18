#!/usr/bin/env python3
"""
Script de test et diagnostic pour vérifier la cohérence du pipeline
"""

import sys
import os

# Ajouter le chemin du projet
sys.path.insert(0, r"C:\Users\rayen\Desktop\LSTM")

from utils import load_model_and_tokenizer, predict_sentiment
import pickle

def test_pipeline():
    """Test complet du pipeline"""
    
    print("\n" + "="*70)
    print("TEST PIPELINE: Entraînement → Prédiction")
    print("="*70 + "\n")
    
    # Chemins
    model_path = 'lstm_model.h5'
    tokenizer_path = 'tokenizer.pkl'
    preprocessor_path = 'preprocessor.pkl'
    
    # 1. Vérifier les fichiers
    print("1️⃣  VÉRIFICATION DES FICHIERS SAUVEGARDÉS")
    print("-" * 70)
    
    files = {
        'Modèle': model_path,
        'Tokenizer': tokenizer_path,
        'Préprocesseur': preprocessor_path
    }
    
    for name, path in files.items():
        exists = os.path.exists(path)
        status = "✅ OK" if exists else "❌ MANQUANT"
        print(f"{name:15} ({path:25}): {status}")
    
    print()
    
    # 2. Charger les composants
    print("2️⃣  CHARGEMENT DES COMPOSANTS")
    print("-" * 70)
    
    try:
        model, tokenizer, preprocessor = load_model_and_tokenizer(
            model_path, tokenizer_path, preprocessor_path
        )
        print("✅ Modèle chargé")
        print(f"✅ Tokenizer chargé (vocabulaire: {len(tokenizer.word_index)} mots)")
        if preprocessor:
            print(f"✅ Préprocesseur chargé (max_features={preprocessor.max_features}, max_length={preprocessor.max_length})")
        else:
            print("❌ Préprocesseur NON trouvé!")
            return
    except Exception as e:
        print(f"❌ Erreur lors du chargement: {e}")
        return
    
    print()
    
    # 3. Tester avec différents textes
    print("3️⃣  TESTS DE PRÉDICTION")
    print("-" * 70)
    
    test_cases = [
        ("POSITIF FORT", "This movie was absolutely fantastic! Amazing acting and brilliant story!"),
        ("NÉGATIF FORT", "Terrible film. Horrible acting and boring story. Complete waste of time."),
        ("NEUTRE/AMBIGU", "It was okay. Some parts were good but some were bad."),
    ]
    
    for category, text in test_cases:
        print(f"\n📝 {category}")
        print(f"   Texte: {text[:60]}...")
        
        result = predict_sentiment(model, preprocessor, text)
        
        if 'error' in result:
            print(f"   ❌ Erreur: {result['error']}")
        else:
            print(f"   Sentiment: {result['sentiment']}")
            print(f"   Score brut (p): {result['score']:.4f}")
            print(f"   Confiance: {result['confidence']*100:.1f}%")
            print(f"   Texte nettoyé: {result['cleaned_text'][:60]}...")
            
            # Diagnostic
            conf_pct = result['confidence'] * 100
            if conf_pct >= 80:
                diag = "✅ Forte - Modèle très confiant"
            elif conf_pct >= 60:
                diag = "⚠️  Moyenne - Modèle modérément confiant"
            else:
                diag = "❌ Faible - Modèle doute (texte ambigu?)"
            
            print(f"   Diagnostic: {diag}")
    
    print("\n" + "="*70)
    print("RÉSUMÉ")
    print("="*70)
    print("""
✅ SI confiance > 80%: Modèle fonctionne bien
⚠️  SI confiance 60-80%: Texte modérément ambigu
❌ SI confiance < 60%: Texte très ambigu ou modèle mal entraîné

→ Pour améliorer: réentraîner avec plus d'epochs (15+)
  ou augmenter la taille du dataset
    """)

if __name__ == "__main__":
    test_pipeline()
