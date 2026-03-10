import pandas as pd
import numpy as np
import re
import string
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Download necessary NLTK data
nltk.download('stopwords')
nltk.download('punkt')

# Load dataset (Fixes parsing errors)
try:
  df = pd.read_csv("hate_speech_dataset.csv", on_bad_lines='skip', encoding='utf-8')

except Exception as e:
    print(f"Error loading dataset: {e}")

# Check dataset structure
print(df.head())

# Ensure the dataset has the correct columns
if 'text' not in df.columns or 'label' not in df.columns:
    raise ValueError("Dataset must have 'text' and 'label' columns.")

# Fix column data types (if needed)
df['text'] = df['text'].astype(str)
df['label'] = df['label'].astype(int)

# Define Preprocessing Function
def preprocess_text(text):
    text = text.lower()  # Convert to lowercase
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)  # Remove URLs
    text = re.sub(r'\@\w+|\#', '', text)  # Remove mentions and hashtags
    text = text.translate(str.maketrans('', '', string.punctuation))  # Remove punctuation
    words = text.split()  # Tokenize text (Fixed issue: using split instead of word_tokenize)
    words = [word for word in words if word not in stopwords.words('english')]  # Remove stopwords
    return " ".join(words)

# Apply preprocessing
df['cleaned_text'] = df['text'].apply(preprocess_text)

# Visualizing label distribution
sns.countplot(x=df['label'])
plt.title("Hate Speech vs. Non-Hate Speech Count")
plt.show()
# Convert text data into numerical vectors using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)  # Limit vocabulary size
X = vectorizer.fit_transform(df['cleaned_text'])
y = df['label']  # 0 = Non-Hate, 1 = Hate Speech
# Split dataset into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Naïve Bayes classifier
model = MultinomialNB()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate Model Performance
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix Visualization
plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues', xticklabels=["Non-Hate", "Hate"], yticklabels=["Non-Hate", "Hate"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['text']
    processed_text = preprocess_text(data)
    vectorized_text = vectorizer.transform([processed_text])
    prediction = model.predict(vectorized_text)[0]
    return jsonify({'prediction': int(prediction)})

if __name__ == '__main__':
    app.run(debug=True)