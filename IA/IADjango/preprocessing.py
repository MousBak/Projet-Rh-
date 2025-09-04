import re
import spacy

# Charger un modèle spaCy plus riche
nlp = spacy.load("en_core_web_md")

def nettoyer_texte(texte: str) -> str:
    """
    Nettoie un CV en supprimant le HTML, la ponctuation et les stopwords.
    Retourne une version lemmatisée.
    """
    if not isinstance(texte, str):
        return ""
    
    texte = re.sub(r'<.*?>', '', texte)  # Suppression HTML
    texte = re.sub(r'[^a-zA-Z0-9 ]', ' ', texte)  # Suppression ponctuation
    texte = texte.lower().strip()
    
    return " ".join([token.lemma_ for token in nlp(texte) if not token.is_stop])
