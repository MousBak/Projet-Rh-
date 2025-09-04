from transformers import pipeline

# Modèle NER spécialisé pour les entités
ner_model = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")

# Liste des compétences connues (peut être enrichie avec LinkedIn/StackOverflow)
competences_connues = {
    "python", "java", "django", "flask", "sql", "nlp", "machine learning",
    "deep learning", "data science", "react", "html", "css", "javascript",
    "docker", "kubernetes", "aws", "pytorch", "tensorflow", "marketing",
    "leadership", "project management", "customer service"
}

def extraire_competences_keywords(texte: str):
    """Détection par mots-clés"""
    if not isinstance(texte, str):
        return []
    return list({kw for kw in competences_connues if kw in texte.lower()})

def extraire_competences_bert(texte: str):
    """Extraction par BERT (NER)"""
    try:
        resultats = ner_model(texte[:800])  # Tronquage pour limiter la longueur
        return list({ent['word'] for ent in resultats})
    except:
        return []
