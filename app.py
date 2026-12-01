
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")

st.title("🎬 CineMatch")
st.subheader("Your Personal Movie Recommendation Engine")
st.write("Rate movies you have watched. CineMatch will discover what you might love next!")

@st.cache_data
def load_data():
    movies = pd.read_csv("ml-latest-small/movies.csv")
    ratings = pd.read_csv("ml-latest-small/ratings.csv")
    return movies, ratings

movies, ratings = load_data()

st.success(f"Database loaded: {len(movies):,} movies")

if "my_ratings" not in st.session_state:
    st.session_state.my_ratings = {}

st.header("⭐ Rate movies you have watched")

movie_titles = sorted(movies["title"].tolist())

selected_movie = st.selectbox("Search for a movie", movie_titles)
rating = st.slider("Your rating", 1, 5, 5)

if st.button("Add My Rating"):
    st.session_state.my_ratings[selected_movie] = rating
    st.success(f"Saved your rating for {selected_movie}")

st.divider()

st.header("❤️ Your Movie Profile")

my_ratings = st.session_state.my_ratings

if my_ratings:
    profile = pd.DataFrame(
        list(my_ratings.items()),
        columns=["Movie", "Your Rating"]
    )
    st.dataframe(profile, use_container_width=True)

    if st.button("Get My Recommendations"):
        # Build user-movie rating matrix
        rating_matrix = ratings.pivot(
            index="userId",
            columns="movieId",
            values="rating"
        )

        # Match your rated movies to MovieLens IDs
        profile_ids = {}
        for title, score in my_ratings.items():
            match = movies[movies["title"] == title]
            if not match.empty:
                profile_ids[match.iloc[0]["movieId"]] = score

        # Find users who rated your movies
        common_ids = [
            movie_id for movie_id in profile_ids
            if movie_id in rating_matrix.columns
        ]

        if len(common_ids) < 2:
            st.warning("Please rate at least 2 movies that are also rated in our database.")
        else:
            # Compare user ratings with your ratings
            similarities = {}

            for user_id, row in rating_matrix[common_ids].iterrows():
                common = row.dropna()

                if len(common) >= 2:
                    target = np.array([profile_ids[m] for m in common.index])
                    actual = common.to_numpy()

                    difference = np.abs(actual - target).mean()
                    similarity = max(0, 1 - difference / 4)

                    if similarity > 0:
                        similarities[user_id] = similarity

            similar_users = pd.DataFrame(
                list(similarities.items()),
                columns=["userId", "similarity"]
            )

            if similar_users.empty:
                st.warning("We couldn't find similar users. Try rating different movies.")
            else:
                # Gather their highly rated movies
                candidates = ratings.merge(
                    similar_users, on="userId"
                )

                candidates = candidates[
                    (candidates["rating"] >= 4) &
                    (~candidates["movieId"].isin(profile_ids))
                ].copy()

                candidates["weighted_rating"] = (
                    candidates["rating"] * candidates["similarity"]
                )

                recommendations = candidates.groupby("movieId").agg(
                    supporters=("userId", "nunique"),
                    weighted_rating=("weighted_rating", "sum"),
                    total_weight=("similarity", "sum"),
                    average_rating=("rating", "mean")
                ).reset_index()

                recommendations["personal_score"] = (
                    recommendations["weighted_rating"] /
                    recommendations["total_weight"]
                )

                recommendations = recommendations[
                    recommendations["supporters"] >= 3
                ]

                recommendations = recommendations.merge(
                    movies[["movieId", "title", "genres"]],
                    on="movieId"
                )

                recommendations = recommendations.sort_values(
                    ["personal_score", "supporters"],
                    ascending=False
                )

                st.divider()
                st.header("🍿 Your Top 10 Recommendations")

                if recommendations.empty:
                    st.warning("Not enough supporting ratings yet. Try rating more movies.")
                else:
                    for _, movie in recommendations.head(10).iterrows():
                        st.subheader(movie["title"])
                        st.write(f"⭐ Predicted score: {movie['personal_score']:.2f}/5")
                        st.write(f"👥 People supporting this movie: {movie['supporters']}")
                        st.caption(f"Genres: {movie['genres']}")
                        st.divider()
else:
    st.info("Rate at least two movies to start receiving recommendations!")
