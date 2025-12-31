import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score

# 1. LOAD DATA
df = pd.read_csv('booking_com-travel_sample.csv')

# 2. PREPROCESSING
# Convert star rating text (e.g., '3 stars') to numeric (3.0)
def clean_star_rating(x):
    if pd.isna(x): return np.nan
    res = ''.join(filter(str.isdigit, str(x)))
    return float(res[0]) if res else np.nan

df['star_rating_numeric'] = df['hotel_star_rating'].apply(clean_star_rating)

# Selecting features and target (Predicting site_review_rating)
features = ['star_rating_numeric', 'image_count', 'room_count', 'latitude', 'longitude']
target = 'site_review_rating'

# Remove rows where the target is missing
df_ml = df[features + [target]].dropna(subset=[target])

# Handle missing values in features using the mean
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(df_ml[features])
y = df_ml[target]

# Split data into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features (important for algorithms like KNN and SVR)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. FIVE TYPES OF ALGORITHMS
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "K-Nearest Neighbors": KNeighborsRegressor(),
    "Support Vector Regressor": SVR()
}

print("--- Model Performance (R2 Score) ---")
best_model = None
best_score = -1

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    score = model.score(X_test_scaled, y_test)
    print(f"{name}: {score:.4f}")
    
    if score > best_score:
        best_score = score
        best_model = model

# 4. SAVE THE BEST MODEL AND SCALER
joblib.dump(best_model, 'hotel_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(imputer, 'imputer.pkl')
print(f"\nSaved the best model: {best_model}")