import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
import joblib

# Step 1: Load data
df = pd.read_csv("career_data.csv")

# Step 2: Combine columns into one text field
df["Combined"] = df["Stream"] + " " + df["Specialization"] + " " + df["Skill"]

# Step 3: TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df["Combined"])
y = df["Recommended_Career"]

# Step 4: Train the model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

# Step 5: Save both model and vectorizer
joblib.dump(model, "career_ai_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("✅ Smart AI Model trained and saved successfully!")
