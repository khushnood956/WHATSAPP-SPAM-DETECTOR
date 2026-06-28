import joblib
import os
from preprocessor import clean_text

# Define model paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TFIDF_PATH = os.path.join(BASE_DIR, 'tfidf_vectorizer.pkl')
MODELS_PATHS = {
    'Naive Bayes': os.path.join(BASE_DIR, 'spam_model_nb.pkl'),
    'Logistic Regression': os.path.join(BASE_DIR, 'spam_model_lr.pkl'),
    'Decision Tree': os.path.join(BASE_DIR, 'spam_model_dt.pkl')
}

# Load vectorizer
try:
    tfidf = joblib.load(TFIDF_PATH)
except Exception as e:
    print(f"Error loading TF-IDF: {e}")
    tfidf = None

# Load models
MODELS = {}
for name, path in MODELS_PATHS.items():
    try:
        if os.path.exists(path):
            MODELS[name] = joblib.load(path)
    except Exception as e:
        print(f"Error loading {name}: {e}")

def predict(text: str, model_name: str = 'Naive Bayes') -> dict:
    """
    Predict if a message is SPAM or HAM using the specified model.
    """
    cleaned = clean_text(text)
    
    # Check if vectorizer is missing
    if tfidf is None:
        return {
            'label': 'ERROR',
            'confidence': 0,
            'model': model_name,
            'cleaned_text': cleaned,
            'error': 'Vectorizer file (tfidf_vectorizer.pkl) is missing.'
        }

    # Check if model is missing
    if model_name not in MODELS:
        return {
            'label': 'ERROR',
            'confidence': 0,
            'model': model_name,
            'cleaned_text': cleaned,
            'error': f'Model {model_name} file is missing or failed to load.'
        }

    try:
        model = MODELS[model_name]
        vec = tfidf.transform([cleaned])
        
        prediction = model.predict(vec)[0]
        
        # Get probability if available
        if hasattr(model, 'predict_proba'):
            probability = model.predict_proba(vec)[0]
            confidence = round(max(probability) * 100, 2)
        else:
            confidence = 100.0 # Default if proba not available

        return {
            'label': 'SPAM' if prediction == 1 else 'HAM',
            'confidence': confidence,
            'model': model_name,
            'cleaned_text': cleaned
        }
    except Exception as e:
        return {
            'label': 'ERROR',
            'confidence': 0,
            'model': model_name,
            'cleaned_text': cleaned,
            'error': str(e)
        }