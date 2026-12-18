import os
import pickle
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import streamlit as st

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="CineMatch | Movie Recommender",
    page_icon="🎬",
    layout="wide",
)

# ==================================================
# TMDB CONFIGURATION
# Keep the key out of the source code: put it in
# .streamlit/secrets.toml as  TMDB_API_KEY = "your-key"
# (or set the TMDB_API_KEY environment variable).
# ==================================================

try:
    TMDB_API_KEY = st.secrets.get("TMDB_API_KEY", "")
except Exception:
    TMDB_API_KEY = ""
TMDB_API_KEY = TMDB_API_KEY or os.getenv("TMDB_API_KEY", "")

TMDB_BASE_URL = "https://api.themoviedb.org/3"
POSTER_URL = "https://image.tmdb.org/t/p/w500"
TOP_N = 5

# ==================================================
# CUSTOM CSS  (CineMatch design: dark cinema + coral)
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@500;700&display=swap');

.stApp { background:#0e0f14; color:#f2f2f5; font-family:'Inter',sans-serif; }
.block-container { max-width:1300px; padding-top:0; padding-bottom:3rem; }
header[data-testid="stHeader"] { background:transparent; }

/* top bar */
.nav { display:flex; align-items:center; justify-content:space-between;
       padding:20px 0; border-bottom:1px solid #262936; margin-bottom:32px; }
.brand { font:700 26px 'Space Grotesk',sans-serif; color:#f2f2f5; }
.brand span { color:#ff7a6e; }
.nav-note { color:#a9adbd; font-size:14px; }

/* hero */
.hero { background:#181a22; border-radius:20px; padding:48px 40px; margin-bottom:36px; }
.hero-tag { color:#ff7a6e; font-weight:600; font-size:13px; letter-spacing:.08em; }
.hero-title { font:700 52px/1.05 'Space Grotesk',sans-serif; margin:14px 0; color:#f2f2f5; }
.hero-title span { color:#ff7a6e; }
.hero-description { color:#a9adbd; max-width:560px; line-height:1.6; }

.section-title { font:700 28px 'Space Grotesk',sans-serif; margin:36px 0 6px; color:#f2f2f5; }
.section-sub { color:#a9adbd; margin-bottom:18px; }

/* cards */
.rank { display:inline-block; background:#c93a2e; color:#fff; font-weight:600;
        font-size:13px; padding:2px 10px; border-radius:12px; margin-bottom:10px; }
.movie-title { font:700 18px/1.2 'Space Grotesk',sans-serif; min-height:44px; margin-top:12px; color:#f2f2f5; }
.movie-meta { color:#a9adbd; font-size:14px; margin:6px 0 10px; }
.bar { height:8px; border-radius:4px; background:#2a2d3a; margin:4px 0 12px; }
.bar > div { height:8px; border-radius:4px; background:#ff7a6e; }
.match { display:flex; justify-content:space-between; font-size:14px; color:#f2f2f5; }
.match b { color:#ff7a6e; }
.poster-missing { height:300px; background:linear-gradient(160deg,#2d4a7a,#10131f);
                  border-radius:12px; display:flex; justify-content:center;
                  align-items:center; color:#a9adbd; }

div[data-testid="stVerticalBlockBorderWrapper"] {
    background:#181a22; border:1px solid #262936; border-radius:16px; transition:.2s;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover { border-color:#ff7a6e; }

.stButton > button { background:#c93a2e; color:#fff; border:none; border-radius:8px;
                     font-weight:600; min-height:44px; }
.stButton > button:hover { background:#e04a3d; color:#fff; border:none; }

div[data-baseweb="select"] > div { background:#181a22; border:1px solid #333747;
                                   border-radius:12px; min-height:48px; }
div[data-testid="stExpander"] { background:#0e0f14; border:1px solid #262936; border-radius:10px; }

.empty-state { background:#181a22; border-radius:16px; padding:44px 20px;
               text-align:center; margin-top:28px; }
.empty-state h3 { font-family:'Space Grotesk',sans-serif; color:#f2f2f5; }
.empty-state p { color:#a9adbd; }
.footer { text-align:center; color:#a9adbd; padding-top:44px; font-size:13px; }
</style>
""", unsafe_allow_html=True)


# ==================================================
# LOAD ML DATA
# ==================================================

@st.cache_data
def load_data():
    with open("movies_dict.pkl", "rb") as file:
        movies = pd.DataFrame(pickle.load(file))
    with open("similarity.pkl", "rb") as file:
        similarity = pickle.load(file)
    return movies, similarity


# ==================================================
# FETCH MOVIE DETAILS (TMDB)
# ==================================================

@st.cache_data(show_spinner=False, ttl=3600)
def fetch_details(title):
    if not TMDB_API_KEY:
        return None
    try:
        response = requests.get(
            f"{TMDB_BASE_URL}/search/movie",
            params={"api_key": TMDB_API_KEY, "query": title, "language": "en-US"},
            timeout=10,
        )
        response.raise_for_status()
        results = response.json().get("results", [])
        if not results:
            return None

        detail = requests.get(
            f"{TMDB_BASE_URL}/movie/{results[0]['id']}",
            params={"api_key": TMDB_API_KEY, "append_to_response": "videos", "language": "en-US"},
            timeout=10,
        )
        detail.raise_for_status()
        data = detail.json()

        trailer = next(
            (
                v["key"]
                for v in data.get("videos", {}).get("results", [])
                if v.get("site") == "YouTube" and v.get("type") == "Trailer"
            ),
            None,
        )
        return {
            "poster": f"{POSTER_URL}{data['poster_path']}" if data.get("poster_path") else None,
            "year": (data.get("release_date") or "")[:4],
            "rating": data.get("vote_average") or 0,
            "overview": data.get("overview") or "",
            "trailer": trailer,
        }
    except requests.RequestException:
        return None


# ==================================================
# ML RECOMMENDATION FUNCTION  -> top N (title, score)
# ==================================================

def recommend(movies, similarity, title, n=TOP_N):
    matching = movies[movies["title"] == title]
    if matching.empty:
        return []
    idx = matching.index[0]
    ranked = sorted(enumerate(similarity[idx]), key=lambda x: x[1], reverse=True)[1:n + 1]
    return [(movies.iloc[i]["title"], float(score)) for i, score in ranked]


# ==================================================
# TRAILER POPUP
# ==================================================

@st.dialog("Watch trailer", width="large")
def show_trailer(title, key):
    st.subheader(title)
    st.video(f"https://www.youtube.com/watch?v={key}")


# ==================================================
# MOVIE CARD
# ==================================================

def render_card(rank, title, score, details):
    with st.container(border=True):
        st.markdown(f'<div class="rank">#{rank}</div>', unsafe_allow_html=True)

        if details and details["poster"]:
            st.image(details["poster"], use_container_width=True)
        else:
            st.markdown('<div class="poster-missing">Poster unavailable</div>', unsafe_allow_html=True)

        st.markdown(f'<div class="movie-title">{title}</div>', unsafe_allow_html=True)

        if details:
            year = details["year"] or "Year unknown"
            rating = f"★ {details['rating']:.1f}/10" if details["rating"] else "No rating"
            st.markdown(f'<div class="movie-meta">{year} · {rating}</div>', unsafe_allow_html=True)

        pct = max(0, min(100, round(score * 100)))
        st.markdown(
            f'<div class="match"><span>Similarity</span><b>{pct}%</b></div>'
            f'<div class="bar"><div style="width:{pct}%"></div></div>',
            unsafe_allow_html=True,
        )

        if not details:
            st.caption("Movie details unavailable")
            return

        if details["overview"]:
            with st.expander("Synopsis"):
                st.write(details["overview"])

        if details["trailer"]:
            if st.button("▶ Watch trailer", key=f"trailer_{rank}_{title}", use_container_width=True):
                show_trailer(title, details["trailer"])
        else:
            st.caption("Trailer unavailable")


# ==================================================
# MAIN APPLICATION
# ==================================================

try:
    movies, similarity = load_data()
except Exception as error:
    st.error(f"Unable to load movie data: {error}")
    st.stop()

# ---------- top bar ----------
st.markdown("""
<div class="nav">
    <div class="brand">Cine<span>Match</span></div>
</div>
""", unsafe_allow_html=True)

# ---------- hero ----------
st.markdown("""
<div class="hero">
    <div class="hero-tag">YOUR PERSONAL MOVIE DISCOVERY PLATFORM</div>
    <div class="hero-title">Discover your next<br><span>favorite movie.</span></div>
    <div class="hero-description">
        Pick a movie you love and CineMatch will find the 5 most similar
        movies for you.
    </div>
</div>
""", unsafe_allow_html=True)

# ---------- search ----------
st.markdown('<div class="section-title">Find movies you love</div>', unsafe_allow_html=True)

selected = st.selectbox(
    "Search for your favorite movie",
    movies["title"].values,
    index=None,
    placeholder="Start typing a movie title...",
    key="movie_select",
)

# ---------- results: top 5 ----------
if selected:
    results = recommend(movies, similarity, selected, TOP_N)

    st.markdown(
        f'<div class="section-title">Top {TOP_N} picks because you liked {selected}</div>',
        unsafe_allow_html=True,
    )

    if results:
        st.markdown(
            f'<div class="section-sub">Ranked by similarity to {selected}.</div>',
            unsafe_allow_html=True,
        )

        titles = [t for t, _ in results]
        with st.spinner("Loading recommendations..."):
            with ThreadPoolExecutor(max_workers=TOP_N) as pool:
                all_details = list(pool.map(fetch_details, titles))

        cols = st.columns(TOP_N)
        for col, rank, (title, score), details in zip(cols, range(1, TOP_N + 1), results, all_details):
            with col:
                render_card(rank, title, score, details)
    else:
        st.warning("No similar movies found.")

else:
    st.markdown("""
    <div class="empty-state">
        <h3>Your next movie is waiting</h3>
        <p>Search for a movie you love above to see your top 5 matches.</p>
    </div>
    """, unsafe_allow_html=True)

# ---------- footer ----------
st.markdown("""

""", unsafe_allow_html=True)
