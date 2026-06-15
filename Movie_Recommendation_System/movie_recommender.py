import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("movies.csv")

# Convert genres into vectors
cv = CountVectorizer()
matrix = cv.fit_transform(movies["genre"])

# Calculate similarity
similarity = cosine_similarity(matrix)

# User input
movie_name = input("Enter Movie Name: ")

# Check movie exists
if movie_name in movies["title"].values:

    index = movies[movies["title"] == movie_name].index[0]

    scores = list(enumerate(similarity[index]))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("\nRecommended Movies:")

    for movie in scores[1:6]:
        print(movies.iloc[movie[0]].title)

else:
    print("Movie Not Found")