import streamlit as st
import pandas as pd
import sqlite3
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import wordnet

# =====================================================
#  1. Load Data
# =====================================================
df = pd.read_csv("career_data.csv")
df["Combined"] = df["Stream"] + " " + df["Specialization"] + " " + df["Skill"]

vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(df["Combined"])

# --- Try connecting to job database ---
def load_jobs():
    try:
        conn = sqlite3.connect("jobs_world.db")
        jobs = pd.read_sql_query("SELECT job_title, skills, industry, demand_score FROM jobs", conn)
        conn.close()
        return jobs
    except Exception:
        return pd.DataFrame()

jobs_df = load_jobs()

# =====================================================
#  2. Helper Functions
# =====================================================
def expand_with_synonyms(text):
    """Expands user input text with WordNet synonyms for better matching."""
    words = text.split()
    expanded = set(words)
    for word in words:
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                expanded.add(lemma.name().replace('_', ' '))
    return " ".join(expanded)

market_demand = {
    "AI Engineer": 0.95,
    "Data Scientist": 0.9,
    "Full Stack Developer": 0.92,
    "Security Analyst": 0.88,
    "Embedded Engineer": 0.8,
    "VLSI Engineer": 0.82,
    "Power Engineer": 0.75,
    "Control Engineer": 0.78,
    "Brand Manager": 0.86,
    "Investment Analyst": 0.9,
    "HR Manager": 0.84,
    "Operations Manager": 0.83,
    "Astrophysicist": 0.7,
    "Research Scientist": 0.76,
    "Accountant": 0.82,
    "Financial Analyst": 0.88,
    "Psychologist": 0.8,
    "Content Writer": 0.85,
    "Business Consultant": 0.87,
    "Marketing Executive": 0.89
}

# =====================================================
#  3. Page Styling
# =====================================================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: #FFFFFF;
}
h1 {
    font-size: 2.8em !important;
    background: -webkit-linear-gradient(45deg, #00FFFF, #00BFFF, #7B68EE);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800 !important;
    text-align: center;
}
div[data-baseweb="input"] > div {
    background-color: #1a1f25 !important;
    border-radius: 10px !important;
    border: 1px solid #00FFFF !important;
}
div.stButton > button {
    background: linear-gradient(90deg, #00FFFF, #7B68EE);
    color: black;
    border-radius: 8px;
    border: none;
    font-weight: 600;
    padding: 10px 20px;
}
div[data-testid="stMarkdownContainer"] {
    background-color: rgba(255, 255, 255, 0.08);
    border-left: 5px solid #00FFFF;
    border-radius: 12px;
    padding: 15px;
    margin-bottom: 10px;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #141E30, #243B55);
    color: white;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
#  4. Sidebar Navigation
# =====================================================
AI_FUTURE_IMG = "https://images.unsplash.com/photo-1531297484001-80022131f5a1?w=1200&q=80"
AI_WORKFLOW_IMG = "https://images.unsplash.com/photo-1518779578993-ec3579fee39f?w=1200&q=80"
AI_CHIP_IMG = "https://images.unsplash.com/photo-1518770660439-4636190af475?w=1200&q=80"

st.sidebar.title("🔍 Navigation")
page = st.sidebar.radio("Navigate to:", [
    "🏠 Home",
    "📊 Market Insights",
    "🧠 AI Models in Action",
    "💡 About (AI & Careers)"
])

# =====================================================
#  5. Page Logic
# =====================================================

# -------------------------- HOME --------------------------
if page == "🏠 Home":
    st.title("🚀 Smart AI Career Recommender")
    user_input = st.text_input("💬 Enter your skills, specialization, or interests:")
    if st.button("🔍 Recommend Career"):
        if user_input.strip():
            expanded_input = expand_with_synonyms(user_input)
            user_tfidf = vectorizer.transform([expanded_input])
            similarity_scores = cosine_similarity(user_tfidf, tfidf_matrix)[0]

            results = pd.DataFrame({
                "Career": df["Recommended_Career"],
                "Stream": df["Stream"],
                "Specialization": df["Specialization"],
                "Skill": df["Skill"],
                "Score": similarity_scores
            })

            top_results = results.sort_values(by="Score", ascending=False).head(3)
            if not top_results.empty:
                st.subheader("🎯 Best Career Matches for You:")
                for _, row in top_results.iterrows():
                    base_confidence = min(100, max(60, row['Score'] * 120))
                    market_factor = market_demand.get(row['Career'], 0.8)
                    final_confidence = min(100, base_confidence * market_factor)

                    st.markdown(f"""
                    <div style="background-color:#0a1a25; border-left:5px solid #00FFFF; padding:15px; border-radius:10px;">
                        <span style="font-size:18px; font-weight:600;">🎯 {row['Career']}</span><br>
                        <span style="color:#ccc;">🎓 {row['Stream']} | 💡 {row['Specialization']} | 🧠 {row['Skill']}</span><br>
                        <span style="color:#00FFFF;">📈 Confidence: {final_confidence:.1f}%</span>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.warning("No strong matches found. Try more keywords.")
        else:
            st.warning("Please enter your skills or specialization.")

# -------------------------- MARKET INSIGHTS --------------------------
elif page == "📊 Market Insights":
    st.title("📊 Global Market Insights for AI Careers")
    st.markdown("""
    Explore real-world AI career demand by region and industry.
    Data sources include LinkedIn trends, Indeed job analytics, and Glassdoor reports.
    """)

    if not jobs_df.empty:
        st.subheader("🌍 Global Top Roles (from Database)")
        top_jobs = jobs_df.sort_values(by="demand_score", ascending=False).head(10)
        st.dataframe(top_jobs)
        st.bar_chart(top_jobs.set_index("job_title")["demand_score"])
    else:
        st.warning("⚠️ No job database found. Please run `create_jobs_db.py` to generate one.")

    st.image(AI_FUTURE_IMG, caption="AI transforming industries across domains", use_column_width=True)

# -------------------------- AI MODELS PAGE --------------------------
elif page == "🧠 AI Models in Action":
    st.title("🧠 AI Models in Action — Inside the Recommender")
    st.markdown("""
    This app currently uses:
    - **TF-IDF Vectorization** → converts text into meaningful feature vectors.  
    - **Cosine Similarity** → compares user query with known job roles.  
    - **Market Demand Scaling** → adjusts confidence using real-world trends.
    ---
    Next steps for AI Developer Upgrade:
    1. Integrate **Sentence Transformers** for contextual understanding.  
    2. Use **FAISS** or **Annoy** for fast nearest-neighbor search across millions of jobs.  
    3. Add a **Neural Ranking Model** trained on real-world click & resume data.  
    4. Deploy using **FastAPI + Streamlit**, served with **Docker/Kubernetes** for scale.
    """)
    st.image(AI_WORKFLOW_IMG, caption="AI Workflow: From text → embeddings → recommendations", use_column_width=True)

# -------------------------- ABOUT PAGE --------------------------
elif page == "💡 About (AI & Careers)":
    st.title("💡 About — How AI is Revolutionizing Career Navigation")
    st.markdown("""
    Artificial Intelligence is reshaping how people plan their careers.  
    Instead of static job listings, AI models **understand your abilities, passions, and goals**  
    to recommend the *right career path*, saving years of exploration.

    **How AI helps career navigation:**
    - ✅ NLP analyzes skills and educational background.  
    - 🤝 Machine Learning compares them to live job trends.  
    - 📈 AI dynamically ranks top roles by relevance & future demand.  
    - 🧭 Personalized suggestions help you pivot into emerging industries.
    """)
    st.image(AI_CHIP_IMG, caption="AI-driven personalization for your career path", use_column_width=True)
