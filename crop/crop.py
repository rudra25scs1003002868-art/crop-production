# (Optional) Install extra packages if needed
# !pip install xgboost --quiet

# Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
import io
from google.colab import files
from google.colab import drive

plt.rcParams['figure.figsize'] = (8,5)


# Upload file
print('Choose CSV file to upload (click and select file)...')
uploaded = files.upload()

csv_path = None
if uploaded:
    csv_path = list(uploaded.keys())[0]
    print('Uploaded file:', csv_path)


# Load dataset
if csv_path is None:
    raise ValueError('No CSV path found.')

df = pd.read_csv(csv_path)
print('Dataset loaded. Shape:', df.shape)
df.head()


# EDA
print('\n--- Info ---\n')
display(df.info())

print('\n--- Describe ---\n')
display(df.describe())

print('\n--- Null counts ---\n')
display(df.isnull().sum())

print('\n--- Duplicates ---\n')
print(df.duplicated().sum())


# Preprocessing
df = df.drop_duplicates().reset_index(drop=True)

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

num_imputer = SimpleImputer(strategy='median')
cat_imputer = SimpleImputer(strategy='most_frequent')

if len(num_cols) > 0:
    df[num_cols] = num_imputer.fit_transform(df[num_cols])

if len(cat_cols) > 0:
    df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

le = LabelEncoder()
for c in cat_cols:
    df[c] = le.fit_transform(df[c].astype(str))

scaler = StandardScaler()


# Features and target
target_column = 'Production'

if target_column not in df.columns:
    raise ValueError("Target column not found")

X = df.drop(columns=[target_column])
y = df[target_column]


# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

if len(num_cols) > 0:
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])


# Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)


# Evaluation
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

print(acc, prec, rec, f1)
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print(cm)


# Visualization
plt.figure()
plt.hist(df[target_column].dropna(), bins=30)
plt.show()

plt.figure()
plt.plot(df[target_column].values[:200])
plt.show()


# Save results
results = X_test.copy()
results['y_true'] = y_test.values
results['y_pred'] = y_pred

results.to_csv('crop_production_results.csv', index=False)

from google.colab import files as gfiles
gfiles.download('crop_production_results.csv')