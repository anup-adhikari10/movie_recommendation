import streamlit as st
import requests

# Configure the page
st.set_page_config(page_title="NextWatch Recommender", page_icon="🍿")

st.title("🍿 NextWatch: Movie Recommender")
st.markdown("Enter a movie you love, and our AI will find similar movies based on their genre profiles!")

# URL where our FastAPI is running
API_URL = "http://127.0.0.1:8000/recommend"

# User Input
movie_input = st.text_input("Enter a movie title (e.g., Toy Story, Jumanji, Casino):")
num_recs = st.slider("How many recommendations?", min_value=1, max_value=10, value=5)

if st.button("Get Recommendations"):
    if movie_input:
        with st.spinner("Asking the AI..."):
            # 1. Hit the FastAPI backend
            params = {"movie_name": movie_input, "num_recommendations": num_recs}
            response = requests.get(API_URL, params=params)

            # 2. Display Results
            if response.status_code == 200:
                data = response.json()
                st.success(f"Because you liked **{data['searched_movie']}**:")

                # Loop through and display beautifully
                for rec in data['recommendations']:
                    with st.expander(f"🎬 {rec['title']} (Match: {rec['similarity_score'] * 100}%)"):
                        st.write(f"**Genres:** {rec['genres'].replace('|', ', ')}")
            else:
                st.error("Error: Movie not found. Please check your spelling and try again!")
    else:
        st.warning("Please enter a movie title first.")