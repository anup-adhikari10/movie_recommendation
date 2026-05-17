System Architecture:

Data Pipeline: Processes user metadata using Scikit-Learn. I replaced heavy Cosine Similarity matrices with a NearestNeighbors algorithm, massively reducing memory consumption.

Backend API: Built a high-performance REST API using FastAPI and uvicorn to serve the model inferences asynchronously.

Frontend UI: Designed an interactive UI using Streamlit, enabling users to seamlessly query the backend and view recommendations in real-time.