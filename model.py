from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def train_model(df):

    # 1. TF-IDF with N-grams
    vectorizer = TfidfVectorizer(ngram_range=(1,2))

    X = vectorizer.fit_transform(df['cleaned'])
    y = df['label']

    # 2. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Train Naive Bayes Model
    model = MultinomialNB(alpha=0.5)
    model.fit(X_train, y_train)
    # -------- TOP SPAM WORDS --------
    feature_names = vectorizer.get_feature_names_out()

# Get indices of spam messages
    import numpy as np
    spam_indices = np.array(y_train == 1)


# Average TF-IDF values for spam class
    spam_tfidf_mean = X_train[spam_indices].mean(axis=0)

# Convert to array
    spam_tfidf_array = spam_tfidf_mean.A1

# Get top 10 indices
    top_indices = spam_tfidf_array.argsort()[-10:][::-1]

    print("\nTop 10 Important Spam Words:")
    for idx in top_indices:
        print(feature_names[idx])


    # 4. Predict
    predictions = model.predict(X_test)

    # 5. Accuracy
    accuracy = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)
    report = classification_report(y_test, predictions)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(report)

    

    return model, vectorizer, accuracy
