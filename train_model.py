import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
from sklearn.preprocessing import LabelEncoder

# Load the dataset
file_path = 'diabetes_dataset.csv'  # Adjust to your path if needed
diabetes_data = pd.read_csv(file_path)

# Encode categorical variables
label_encoders = {}
for column in diabetes_data.columns:
    if diabetes_data[column].dtype == object:
        le = LabelEncoder()
        diabetes_data[column] = le.fit_transform(diabetes_data[column])
        label_encoders[column] = le

# Save the label encoders for future use
joblib.dump(label_encoders, 'label_encoders.pkl')

# Split the data into features and target
X = diabetes_data.drop('Outcome', axis=1)
y = diabetes_data['Outcome']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the Random Forest classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Evaluate the model
y_pred = rf_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy * 100:.2f}%')

# Save the trained model
model_path = 'diabetes_rf_model.pkl'
joblib.dump(rf_model, model_path)
print(f'Model saved to {model_path}')
