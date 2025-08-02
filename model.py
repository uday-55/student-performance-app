import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("StudentsPerformance.csv")

# Preprocess
df['avg_score'] = (df['math score'] + df['reading score'] + df['writing score']) / 3
df['label'] = df['avg_score'].apply(lambda x: 1 if x > 70 else 0)

df['test preparation course'] = df['test preparation course'].map({'none': 0, 'completed': 1})
df['gender'] = df['gender'].map({'male': 0, 'female': 1})

X = df[['math score', 'reading score', 'writing score', 'test preparation course', 'gender']]
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model for use
import joblib
joblib.dump(model, 'student_model.pkl')
