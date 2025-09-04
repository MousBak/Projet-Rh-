import pandas as pd
from preprocessing import nettoyer_texte
from extraction import extraire_competences_keywords, extraire_competences_bert
from scoring import score_matching, score_pondere, score_sbert

# === CONFIGURATION ===
csv_path = "Resume.csv"
result_path = "resultats.csv"

# === CHARGEMENT DU DATASET ===
df = pd.read_csv(csv_path)
print("✅ Dataset chargé :", len(df), "CVs")

# === PIPELINE ===
print("\n🔹 Nettoyage...")
df["texte_nettoye"] = df["Resume_str"].apply(nettoyer_texte)

print("🔹 Extraction des compétences...")
df["competences_keywords"] = df["texte_nettoye"].apply(extraire_competences_keywords)
df["competences_bert"] = df["Resume_str"].apply(extraire_competences_bert)

# Fusionner les deux approches
df["competences_finales"] = df.apply(
    lambda row: list(set(row["competences_keywords"] + row["competences_bert"])),
    axis=1
)

print("🔹 Scoring basique...")
df["score_matching"] = df["competences_finales"].apply(score_matching)
df["score_pondere"] = df["competences_finales"].apply(score_pondere)

# Description de poste
job_description = """
We are looking for an HR Specialist with strong skills in recruitment, payroll,
employee training, leadership, project management and communication.
"""

print("🔹 Scoring avancé (Sentence-BERT)...")
df["score_sbert"] = score_sbert(df["Resume_str"].tolist(), job_description)

# Trier les CV
df_sorted = df.sort_values(by="score_sbert", ascending=False)

# Sauvegarder
df_sorted.to_csv(result_path, index=False)
print("\n✅ Analyse terminée ! Résultats sauvegardés dans :", result_path)
print("\nTop 5 CV pertinents :")
print(df_sorted[["Resume_str", "competences_finales", "score_sbert"]].head())
