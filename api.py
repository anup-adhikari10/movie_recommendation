from fastapi import FastAPI, HTTPException
import pickle
import pandas as pd

app = FastAPI(title="Movie Recommendation API")

# 1. Load the trained model and data at startup
print("Loading model artifacts...")
with open('nn_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('tfidf_vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)
with open('movies_df.pkl', 'rb') as f:
    df = pickle.load(f)


@app.get("/")
def home():
    return {"message": "Welcome to the Movie Recommender API. Go to /docs to test it!"}


@app.get("/recommend")
def recommend_movie(movie_name: str, num_recommendations: int = 5):
    # 2. Search for the exact movie title in our dataframe
    search_title = movie_name.strip().lower()
    match = df[df['clean_title'] == search_title]

    if match.empty:
        raise HTTPException(status_code=404, detail="Movie not found in database. Try another one!")

    # Get the index of the first match
    idx = match.index[0]
    movie_genres = df.loc[idx, 'clean_genres']

    # 3. Vectorize the genres of the searched movie
    vectorized_genres = tfidf.transform([movie_genres])

    # 4. Ask the NearestNeighbors model for the closest matches
    distances, indices = model.kneighbors(vectorized_genres, n_neighbors=num_recommendations + 1)

    recommendations = []
    # Start at 1 to skip the 0th item (which is the searched movie itself)
    for i in range(1, len(distances[0])):
        rec_idx = indices[0][i]
        recommendations.append({
            "title": df.iloc[rec_idx]['title'],
            "genres": df.iloc[rec_idx]['genres'],
            "similarity_score": round(1 - distances[0][i], 4)  # Convert distance to similarity
        })

    return {
        "searched_movie": df.loc[idx, 'title'],
        "recommendations": recommendations
    }