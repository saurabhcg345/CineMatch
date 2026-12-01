
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 CineMatch")
st.subheader("Your Personal Genre-Based Movie Recommender")

st.write(
    "Tell us which movies you enjoy. "
    "CineMatch will find other movies with similar genres!"
)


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

selected_movie = st.selectbox(
    "Search for a movie",
    movie_titles
)

rating = st.slider(
    "Your rating",
    1,
    5,
    5
)

if st.button("Add My Rating"):
    st.session_state.my_ratings[selected_movie] = rating
    st.success(f"You rated {selected_movie}: {rating}/5")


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

        # Build your preferred genre profile
        genre_weights = {}

        for title, score in my_ratings.items():

            movie = movies[movies["title"] == title]

            if movie.empty:
                continue

            genres = movie.iloc[0]["genres"].split("|")

            # Higher-rated movies influence preferences more
            weight = max(0.1, score - 2.5)

            for genre in genres:
                if genre != "(no genres listed)":
                    genre_weights[genre] = (
                        genre_weights.get(genre, 0) + weight
                    )

        if not genre_weights:
            st.warning("No genres found in your movie profile.")

        else:

            total_preference = sum(genre_weights.values())

            # Calculate genre match for every candidate
            recommendations = movies.copy()

            watched_movies = set(my_ratings.keys())

            recommendations = recommendations[
                ~recommendations["title"].isin(watched_movies)
            ].copy()

            movie_stats = ratings.groupby("movieId").agg(
                average_rating=("rating", "mean"),
                rating_count=("rating", "count")
            ).reset_index()

            recommendations = recommendations.merge(
                movie_stats,
                on="movieId",
                how="left"
            )

            recommendations["average_rating"] = (
                recommendations["average_rating"].fillna(0)
            )

            recommendations["rating_count"] = (
                recommendations["rating_count"].fillna(0)
            )

            def calculate_genre_match(movie_genres):

                genres = movie_genres.split("|")

                genres = [
                    g for g in genres
                    if g != "(no genres listed)"
                ]

                if not genres:
                    return 0

                matching_weight = sum(
                    genre_weights.get(g, 0)
                    for g in genres
                )

                matched_genres = sum(
                    1 for g in genres
                    if g in genre_weights
                )

                coverage = matched_genres / len(genres)

                return (
                    matching_weight / total_preference
                ) * coverage * 100

            recommendations["genre_match"] = (
                recommendations["genres"].apply(
                    calculate_genre_match
                )
            )

            recommendations = recommendations[
                recommendations["genre_match"] > 0
            ]

            recommendations = recommendations.sort_values(
                ["genre_match", "average_rating", "rating_count"],
                ascending=False
            )

            st.divider()
            st.header("🍿 Your Top 10 Genre Matches")

            if recommendations.empty:
                st.warning("No matching movies found.")

            else:

                for _, movie in recommendations.head(10).iterrows():

                    st.subheader(movie["title"])

                    st.write(
                        f"🎯 Genre match: "
                        f"{movie['genre_match']:.1f}%"
                    )

                    st.write(
                        f"⭐ MovieLens average rating: "
                        f"{movie['average_rating']:.2f}/5"
                    )

                    st.caption(
                        f"Genres: {movie['genres']}"
                    )

                    st.divider()

else:
    st.info(
        "Rate at least one movie to discover similar genres!"
    )
