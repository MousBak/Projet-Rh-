from sentence_transformers import SentenceTransformer, util

# Chargement du modèle Sentence-BERT
sbert_model = SentenceTransformer("all-MiniLM-L6-v2")

competences_requises = ["customer service", "management", "marketing", "training", "leadership", "project management"]

competences_ponderees = {
    "customer service": 0.9,
    "management": 1.0,
    "marketing": 0.8,
    "training": 0.7,
    "leadership": 0.9,
    "project management": 1.0
}

def score_matching(competences_cv):
    """Score simple basé sur la présence des compétences requises"""
    if not competences_cv:
        return 0.0
    return len(set(competences_cv) & set(competences_requises)) / len(competences_requises)

def score_pondere(competences_cv):
    """Score pondéré basé sur l'importance des compétences"""
    if not competences_cv:
        return 0.0
    score = sum(competences_ponderees.get(c.lower(), 0) for c in competences_cv)
    return score / sum(competences_ponderees.values())

def score_sbert(cv_texts, job_description):
    """Score de similarité sémantique avec Sentence-BERT"""
    job_vector = sbert_model.encode(job_description, convert_to_tensor=True)
    cv_vectors = sbert_model.encode(cv_texts, convert_to_tensor=True)
    similarities = util.pytorch_cos_sim(cv_vectors, job_vector)
    return similarities.cpu().numpy()
