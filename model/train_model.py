import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
import warnings
warnings.filterwarnings('ignore')

# Load dataset
df = pd.read_csv('../dataset/mobile_price_india_realistic.csv')

print("Dataset shape:", df.shape)
print("\nData types:")
print(df.dtypes)
print("\nMissing values:")
print(df.isnull().sum())

# Data Cleaning
# Remove duplicates
df = df.drop_duplicates()
print(f"\nAfter removing duplicates: {df.shape}")

# Handle outliers using IQR method for price
Q1 = df['price'].quantile(0.25)
Q3 = df['price'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
df = df[(df['price'] >= lower_bound) & (df['price'] <= upper_bound)]
print(f"After removing price outliers: {df.shape}")

# Feature Engineering
# Create processor score mapping
processor_scores = {
    'Snapdragon 8 Gen 3': 100, 'A16 Bionic': 100, 'Dimensity 9200': 98,
    'Snapdragon 8 Gen 2': 95, 'A15 Bionic': 95, 'Dimensity 9000': 95,
    'Snapdragon 8+ Gen 1': 90, 'A14 Bionic': 90,
    'Snapdragon 888': 85, 'Snapdragon 870': 80,
    'Helio G99': 75, 'Snapdragon 778G': 75,
    'Helio G96': 70, 'Snapdragon 750G': 70,
    'Snapdragon 732G': 65, 'Helio G88': 65,
    'Snapdragon 720G': 60, 'Helio G85': 60,
    'Snapdragon 695': 55, 'Snapdragon 680': 50,
    'Snapdragon 662': 45
}

df['processor_score'] = df['processor'].map(processor_scores).fillna(50)

# Create camera score (considering multiple cameras)
df['camera_score'] = df['camera']  # For simplicity, using main camera MP

# Create battery efficiency score
df['battery_efficiency'] = df['battery'] / 1000  # Normalize to 0-6 range

# Encode categorical variables
le_company = LabelEncoder()
df['company_encoded'] = le_company.fit_transform(df['company'])

# Feature selection - include launch price for better prediction
features = ['old', 'battery', 'ram', 'storage', 'processor_score', 'camera_score',
           'charging_watt', 'company_encoded', 'launch_price_inr']
target = 'price'

X = df[features]
y = df[target]

# Check for multicollinearity
correlation_matrix = X.corr()
print("\nCorrelation matrix:")
print(correlation_matrix)

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

print(f"\nTraining set: {X_train.shape}")
print(f"Testing set: {X_test.shape}")

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# Evaluation
print("\nModel Evaluation:")
print("Training R² Score:", r2_score(y_train, y_pred_train))
print("Testing R² Score:", r2_score(y_test, y_pred_test))
print("Training MAE:", mean_absolute_error(y_train, y_pred_train))
print("Testing MAE:", mean_absolute_error(y_test, y_pred_test))
print("Training RMSE:", np.sqrt(mean_squared_error(y_train, y_pred_train)))
print("Testing RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_test)))

# Feature importance
feature_importance = pd.DataFrame({
    'feature': features,
    'importance': abs(model.coef_)
})
feature_importance = feature_importance.sort_values('importance', ascending=False)
print("\nFeature Importance:")
print(feature_importance)

# Save model and preprocessing objects
joblib.dump(model, 'mobile_price_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(le_company, 'label_encoder_company.pkl')

# Save feature list
with open('features.txt', 'w') as f:
    for feature in features:
        f.write(feature + '\n')

print("\nModel and preprocessing objects saved successfully!")