import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
import joblib

# Step 1: Expanded Dataset
data = {
    'Stream': [
        'B.Tech CSE', 'B.Tech CSE', 'B.Tech CSE', 'B.Tech ECE', 'B.Tech ECE',
        'B.Tech Mechanical', 'B.Tech Mechanical', 'B.Tech Civil', 'B.Tech Civil',
        'B.Com', 'B.Com', 'BBA', 'BBA', 'BA Arts', 'BA Arts'
    ],
    'Skill': [
        'Python', 'Machine Learning', 'Web Development', 'Embedded Systems', 'VLSI Design',
        'AutoCAD', 'Robotics', 'Surveying', 'Structural Design',
        'Accounting', 'Finance', 'Marketing', 'Business Analytics', 'Content Writing', 'Graphic Design'
    ],
    'Recommended_Career': [
        'Software Developer', 'AI Engineer', 'Full Stack Developer', 'IoT Engineer', 'Chip Design Engineer',
        'Mechanical Designer', 'Automation Engineer', 'Civil Engineer', 'Architectural Planner',
        'Accountant', 'Financial Analyst', 'Marketing Strategist', 'Business Analyst', 'Copywriter', 'Creative Designer'
    ]
}

# Step 2: DataFrame
df = pd.DataFrame(data)

# Step 3: Encode skills numerically
df['Skill_id'] = df.index

# Step 4: Train model
X = df[['Skill_id']]
y = df['Recommended_Career']

model = KNeighborsClassifier(n_neighbors=1)
model.fit(X, y)

# Step 5: Function for recommendation
def recommend_career(stream, skill_name):
    # Filter dataset by stream
    filtered_df = df[df['Stream'] == stream]

    if skill_name not in filtered_df['Skill'].values:
        return "Skill not found for this stream. Try again!"

    skill_id = filtered_df.loc[filtered_df['Skill'] == skill_name, 'Skill_id'].values[0]
    prediction = model.predict([[skill_id]])[0]
    return prediction


# Step 6: Save model and data
joblib.dump(model, "career_model.pkl")
df.to_csv("career_data.csv", index=False)
print("✅ Model trained and saved as 'career_model.pkl' and 'career_data.csv'")
