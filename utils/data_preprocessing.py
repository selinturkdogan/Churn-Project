import pandas as pd
from pathlib import Path

# Project structure
BASE_DIR = Path(__file__).resolve().parent.parent

# Data folder
DATA_DIR = BASE_DIR / "data"

# CSV file
CSV_PATH = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

print("CSV path:", CSV_PATH)
print("Is there a file?:", CSV_PATH.exists())

df = pd.read_csv(CSV_PATH)
print(df.head())

print("\n--- General Information ---")
print(df.info())

print("\n--- Missing Value Numbers ---")
print(df.isnull().sum())

print("\n--- Statistics (Numerical) ---")
print(df.describe())


print("\n--- TotalCharges Transformation ---")

# Make the blanks NaN, then convert to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")

print("TotalCharges type:", df["TotalCharges"].dtype)
print("TotalCharges missing number of values:", df["TotalCharges"].isnull().sum())


print("\n--- Cleaning of missing values ---")

# Delete the lines with missing TotalCharges
df = df.dropna(subset=["TotalCharges"])

print("Number of rows after cleaning:", df.shape[0])


print("\n--- Target and ID Operations ---")

# customerID will not be used for the model
df = df.drop(columns=["customerID"])

# Make the target variable binary
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

print("Churn distribution:")
print(df["Churn"].value_counts())


print("\n--- Encoding Categorical Variables ---")

# Separate features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

# Identify categorical and numerical columns
categorical_cols = X.select_dtypes(include=["object"]).columns
numerical_cols = X.select_dtypes(exclude=["object"]).columns

print("Categorical columns:")
print(categorical_cols.tolist())

print("\nNumerical columns:")
print(numerical_cols.tolist())

# Apply One-Hot Encoding to categorical variables
X_encoded = pd.get_dummies(
    X,
    columns=categorical_cols,
    drop_first=True
)

print("\nNumber of features after encoding:", X_encoded.shape[1])


from sklearn.preprocessing import StandardScaler

print("\n--- Feature Scaling (Standardization) ---")

scaler = StandardScaler()

X_scaled = X_encoded.copy()
X_scaled[numerical_cols] = scaler.fit_transform(X_encoded[numerical_cols])

print("Scaled feature sample:")
print(X_scaled[numerical_cols].head())


from sklearn.decomposition import PCA

print("\n--- PCA Analysis ---")

pca = PCA()
pca.fit(X_scaled)

explained_variance_ratio = pca.explained_variance_ratio_
cumulative_variance = explained_variance_ratio.cumsum()

print("Explained variance ratio (first 10 components):")
print(explained_variance_ratio[:10])

print("\nCumulative explained variance (first 10 components):")
print(cumulative_variance[:10])

# Find number of components for 90% variance
n_components_90 = (cumulative_variance >= 0.90).argmax() + 1
print("\nNumber of components for 90% variance:", n_components_90)


print("\n--- Applying PCA with 13 Components ---")

pca_final = PCA(n_components=13)
X_pca = pca_final.fit_transform(X_scaled)

print("Shape of X_pca:", X_pca.shape)

from sklearn.model_selection import train_test_split

print("\n--- Train-Test Split ---")

X_train, X_test, y_train, y_test = train_test_split(
    X_pca,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training set shape:", X_train.shape)
print("Test set shape:", X_test.shape)


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

print("\n--- Logistic Regression Model ---")

# Initialize the model
log_reg = LogisticRegression(max_iter=1000, random_state=42)

# Train the model
log_reg.fit(X_train, y_train)

# Predictions
y_pred = log_reg.predict(X_test)

# Evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


from sklearn.ensemble import RandomForestClassifier

print("\n--- Random Forest Model ---")

# Initialize the model
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

# Train the model
rf_model.fit(X_train, y_train)

# Predictions
y_pred_rf = rf_model.predict(X_test)

# Evaluation metrics
accuracy_rf = accuracy_score(y_test, y_pred_rf)
precision_rf = precision_score(y_test, y_pred_rf)
recall_rf = recall_score(y_test, y_pred_rf)
f1_rf = f1_score(y_test, y_pred_rf)

print("Accuracy:", accuracy_rf)
print("Precision:", precision_rf)
print("Recall:", recall_rf)
print("F1-score:", f1_rf)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))


from sklearn.neural_network import MLPClassifier

print("\n--- Neural Network (MLP) Model ---")

# Initialize the neural network
mlp_model = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    solver="adam",
    max_iter=500,
    random_state=42
)

# Train the model
mlp_model.fit(X_train, y_train)

# Predictions
y_pred_mlp = mlp_model.predict(X_test)

# Evaluation metrics
accuracy_mlp = accuracy_score(y_test, y_pred_mlp)
precision_mlp = precision_score(y_test, y_pred_mlp)
recall_mlp = recall_score(y_test, y_pred_mlp)
f1_mlp = f1_score(y_test, y_pred_mlp)

print("Accuracy:", accuracy_mlp)
print("Precision:", precision_mlp)
print("Recall:", recall_mlp)
print("F1-score:", f1_mlp)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_mlp))
