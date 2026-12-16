
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load the dataset
df = pd.read_csv("data/reviews.csv")

print("Dataset loaded successfully!")
print("Total reviews:", len(df))

# 2. Separate reviews and sentiment labels
X = df["review"]
y = df["sentiment"]

# 3. Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 4. Create the AI pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2)
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )
])

# 5. Train the model
model.fit(X_train, y_train)

print("\nAI model training completed!")

# 6. Make predictions
y_pred = model.predict(X_test)

# 7. Calculate model accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# 8. Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 9. Create confusion matrix
labels = ["Negative", "Neutral", "Positive"]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("Sentiment Analysis Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")

Path("results").mkdir(exist_ok=True)

plt.tight_layout()
plt.savefig("results/confusion_matrix.png")
plt.close()

# 10. Save the trained model
Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/sentiment_model.pkl")

print("\nModel saved successfully!")
print("Location: models/sentiment_model.pkl")
print("Confusion matrix saved in results folder.")
