import pandas as pd
import pickle
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

print("1. Loading movies.csv...")
df = pd.read_csv('movies.csv')


df['clean_title'] = df['title'].apply(lambda x: re.sub(r'\(\d{4}\)', '', x).strip().lower())
# Replace '|' with spaces so TF-IDF can read them as separate words
df['clean_genres'] = df['genres'].str.replace('|', ' ')

print("2. Vectorizing Data...")
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['clean_genres'])

print("3. Training Nearest Neighbors Model...")

model = NearestNeighbors(metric='cosine', algorithm='brute')
model.fit(tfidf_matrix)

print("4. Saving the artifacts...")

with open('nn_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)
with open('movies_df.pkl', 'wb') as f:
    pickle.dump(df, f)

print("✅ Model successfully built and saved!")