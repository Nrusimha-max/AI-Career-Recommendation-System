import sqlite3
import csv

# Create SQLite DB
conn = sqlite3.connect("jobs_world.db")
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_title TEXT,
    skills TEXT,
    industry TEXT,
    location TEXT,
    description TEXT,
    demand_score REAL
)
""")

sample_data = [
    ("AI Engineer", "python, pytorch, deep learning, nlp", "Software", "India", "Build intelligent systems and AI models", 0.95),
    ("Data Scientist", "python, pandas, sklearn, data analysis", "Software", "US", "Analyze and interpret complex data", 0.9),
    ("Full Stack Developer", "react, node, express, mongodb", "Software", "Global", "Build scalable web applications", 0.92),
    ("MLOps Engineer", "docker, kubernetes, ci/cd, mlflow", "DevOps", "Global", "Deploy and monitor ML pipelines", 0.91)
]

cur.executemany("INSERT INTO jobs (job_title, skills, industry, location, description, demand_score) VALUES (?, ?, ?, ?, ?, ?)", sample_data)
conn.commit()
conn.close()

print("✅ jobs_world.db created and sample data inserted.")
