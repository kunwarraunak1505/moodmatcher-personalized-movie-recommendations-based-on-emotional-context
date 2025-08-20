import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Sample movie data (replace with actual data for a real application)
data = {
    'title': ['The Shawshank Redemption', 'The Dark Knight', 'Pulp Fiction', 'Forrest Gump', 'Inception'],
    'genre': ['Drama', 'Action', 'Crime', 'Drama', 'Sci-Fi'],
    'mood': ['Hopeful', 'Intense', 'Dark', 'Uplifting', 'Mind-bending'],
    'rating': [9.3, 9.0, 8.9, 8.8, 8.8]
}
df = pd.DataFrame(data)

# Feature Engineering (simplified for this example)
df['genre_encoded'] = pd.factorize(df['genre'])[0]
df['mood_encoded'] = pd.factorize(df['mood'])[0]

# Create a feature matrix
feature_matrix = df[['genre_encoded', 'mood_encoded', 'rating']].values

# Calculate cosine similarity (replace with more sophisticated methods if needed)
similarity_matrix = cosine_similarity(feature_matrix)

# Example: Recommend movies based on a specific mood (e.g., "Hopeful")
target_mood = "Hopeful"
target_index = df[df['mood'] == target_mood].index[0]

# Get similarity scores for the target mood
similarity_scores = similarity_matrix[target_index]

# Get indices of recommended movies (excluding the target movie itself)
recommended_indices = np.argsort(similarity_scores)[:-2:-1]

# Print recommendations
print(f"Recommended movies for '{target_mood}' mood:")
for index in recommended_indices:
    print(df['title'][index])

#Further improvements could include:
#1. User profiles with mood preferences.
#2. More sophisticated feature engineering (e.g., TF-IDF for text features).
#3. Advanced recommendation algorithms (e.g., collaborative filtering).
#4. Handling of missing data.
#5. Integration with external movie databases (e.g., TMDB, OMDb).