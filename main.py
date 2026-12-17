# main.py
# Jalankan lokal: TMDB_TOKEN="token_kamu" .venv/bin/python -m uvicorn main:app --reload --port 8000

import os
import urllib.request
import json
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import recommender

app = FastAPI(title="CineGlass — Movie Recommender API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TMDB_TOKEN = os.getenv("TMDB_TOKEN", "").strip()
_POSTER_CACHE: dict[int, str | None] = {}


@app.get("/")
def serve_frontend():
    return FileResponse("index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "total_movies": len(recommender.DF),
        "tmdb_enabled": bool(TMDB_TOKEN),
    }


@app.get("/api/featured")
def featured_movies(limit: int = Query(6, ge=1, le=20)):
    # Rekomendasi atas website: top segmen by rating
    return recommender.top_rated(limit)


@app.get("/api/popular")
def popular_movies(limit: int = Query(9, ge=1, le=20)):
    # Kartu "Sedang populer": film sudah rilis dengan popularitas tertinggi
    df = recommender.DF
    top = df[df["is_released"]].sort_values("popularity", ascending=False).head(limit)
    return [recommender._format(r) for _, r in top.iterrows()]


@app.get("/api/search")
def api_search(q: str = Query("", min_length=0), limit: int = Query(10, ge=1, le=30)):
    return recommender.search_titles(q, limit=limit)


@app.get("/api/recommend/{movie_id}")
def api_recommend(
    movie_id: int,
    mode: str = Query("knn", pattern="^(knn|cluster)$"),
    n: int = Query(6, ge=1, le=20),
    exclude_upcoming: bool = Query(False),
):
    try:
        selected, recs = recommender.recommend(
            movie_id, mode=mode, top_n=n, exclude_upcoming=exclude_upcoming
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if selected is None:
        raise HTTPException(status_code=404, detail="Film tidak ditemukan")

    return {"selected": selected, "recommendations": recs}


@app.get("/api/poster/{movie_id}")
def get_poster(movie_id: int):
    # Mengambil poster dari TMDB lewat server agar token tidak bocor di GitHub/frontend
    if not TMDB_TOKEN:
        return {"poster_url": None}
    if movie_id in _POSTER_CACHE:
        return {"poster_url": _POSTER_CACHE[movie_id]}

    url = f"https://api.themoviedb.org/3/movie/{movie_id}"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {TMDB_TOKEN}",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            path = data.get("poster_path")
            poster_url = f"https://image.tmdb.org/t/p/w500{path}" if path else None
            _POSTER_CACHE[movie_id] = poster_url
            return {"poster_url": poster_url}
    except Exception:
        _POSTER_CACHE[movie_id] = None
        return {"poster_url": None}