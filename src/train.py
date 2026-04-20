import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from catboost import CatBoostClassifier


df = pd.read_csv('data/spam.csv', encoding='latin-1')

df.drop(['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], axis=1, inplace=True)

print(f'{len(df)} messages have been loaded')

X = df['v2']
y = df['v1'].map({'ham': 0, 'spam': 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train_df = pd.DataFrame({'text': X_train})
X_test_df = pd.DataFrame({'text': X_test})

model = CatBoostClassifier(
    iterations=1500,
    depth=5,
    learning_rate=0.1,
    auto_class_weights='Balanced',
    verbose=10,
)

model.fit(
    X_train_df, y_train,
    text_features=['text']
)

y_pred = model.predict(X_test_df)
y_proba = model.predict_proba(X_test_df)[:, 1]

model.save_model('spam_detector1.cbm')

print(classification_report(y_test, y_pred))

print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba)}")
