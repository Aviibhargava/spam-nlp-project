import pandas as pd
from preprocess import preprocess_text
from model import train_model

# Load Dataset
df = pd.read_csv("spam.csv", encoding='latin-1')

# Keep only required columns
df = df[['v1', 'v2']]
df.columns = ['label', 'message']
df.dropna(subset=['message'], inplace=True)

# Convert labels to numbers
df['label'] = df['label'].map({'ham': 0, 'spam': 1})
df.dropna(inplace=True)

# Apply preprocessing
df['cleaned'] = df['message'].apply(preprocess_text)

# Train model
model, vectorizer, accuracy = train_model(df)

print("\nModel Accuracy:", accuracy)

# Prediction function
def predict_spam(text):
    processed = preprocess_text(text)
    vector = vectorizer.transform([processed])
    result = model.predict(vector)

    if result[0] == 1:
        return "Spam"
    else:
        return "Not Spam"

# Live Input Loop
while True:
    user_input = input("\nEnter message (type 'exit' to stop): ")

    if user_input.lower() == "exit":
        break

    print("Prediction:", predict_spam(user_input))
