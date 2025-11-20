import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Get the data
print("Loading data...")
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

# 2. Clean the data
# Fill missing ages with the average age (29)
df['Age'] = df['Age'].fillna(df['Age'].mean())
# Convert 'sex' to numbers: Male=0, Female=1
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# 3. Select features (X) and target (y)
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch']
X = df[features]
y = df['Survived']

# 4. Train the model
print("Training model...")
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=1)
model.fit(X, y)

# 5. Save the model to a file
joblib.dump(model, 'titanic_model.pkl')
print("Success! Model saved as 'titanic_model.pkl'")