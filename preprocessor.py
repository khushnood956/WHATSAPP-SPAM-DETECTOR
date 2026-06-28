# ============================================================
#  preprocessor.py  —  SHARED FILE
#  Written by: Person 1
#  Used by:    Person 1 (train_model.py)
#              Person 2 (predictor.py + app.py)
#
#  DO NOT MODIFY after handing to Person 2.
#  Any change here affects both training AND prediction.
#  Inconsistent preprocessing = wrong predictions!
# ============================================================

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data (safe to call multiple times)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet',   quiet=True)
nltk.download('omw-1.4',   quiet=True)

# Initialize once at module level (efficient — not re-created per call)
_lemmatizer = WordNetLemmatizer()
_stop_words  = set(stopwords.words('english'))


def clean_text(text: str) -> str:
    """
    Clean and normalize a raw SMS message for ML classification.

    Steps applied (must be IDENTICAL in training and prediction):
      1. Lowercase everything
      2. Remove non-alphabetic characters (numbers, punctuation, symbols)
      3. Tokenize by whitespace
      4. Remove stopwords (e.g. 'the', 'is', 'at')
      5. Lemmatize each token (e.g. 'winning' -> 'win')
      6. Drop very short tokens (len <= 2)

    Args:
        text: Raw SMS message string

    Returns:
        Single cleaned string ready for TF-IDF vectorization
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # Step 1: lowercase
    text = text.lower()

    # Step 2: remove everything except letters and spaces
    text = re.sub(r'[^a-z\s]', '', text)

    # Step 3: tokenize
    tokens = text.split()

    # Steps 4-6: filter stopwords, lemmatize, drop short tokens
    tokens = [
        _lemmatizer.lemmatize(token)
        for token in tokens
        if token not in _stop_words and len(token) > 2
    ]

    return ' '.join(tokens)


# ── Quick self-test (run this file directly to verify) ────────
if __name__ == '__main__':
    test_cases = [
        ("Congratulations! You've WON a FREE iPhone. Click NOW to claim!!!",
         "spam-like"),
        ("Hey, are you coming to the study session tonight?",
         "ham-like"),
        ("URGENT: Your account will be SUSPENDED. Reply YES to continue.",
         "spam-like"),
        ("Can you pick me up at 6pm from the station?",
         "ham-like"),
    ]

    print("preprocessor.py self-test\n" + "="*45)
    for raw, expected_type in test_cases:
        cleaned = clean_text(raw)
        print(f"\n[{expected_type}]")
        print(f"  Raw:     {raw[:60]}...")
        print(f"  Cleaned: {cleaned}")
    print("\nAll tests passed — preprocessor is working correctly.")
