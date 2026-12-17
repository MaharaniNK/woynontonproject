"""Logika rekomendasi film. Dimuat SEKALI saat aplikasi web start."""
import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity

ARTIFACT_PATH = "movie_recommender_artifacts.joblib"

_A = joblib.load(ARTIFACT_PATH)
DF = _A["df_movies"].reset_index(drop=True)        # posisi baris = baris di semua matriks
T = _A["T_text"].tocsr()                           # TF-IDF (L2-normalized)
Z_SIM = _A["Z_sim"]                                # profil angka (vote, rating, tahun) terpotong +-2
Z_SEG = _A["Z_seg"]                                # koordinat (popularitas, tanggal rilis) terstandarisasi
G = _A["G_genre"]                                  # multi-hot genre
W, SIGMA, POOL = _A["weights"], _A["sigma"], _A["pool"]

N = len(DF)
LANG = DF["original_language"].to_numpy()
CLUSTER = DF["cluster"].to_numpy()
KNN_TEXT = NearestNeighbors(metric="cosine", algorithm="brute").fit(T)

_TODAY = pd.Timestamp.today().normalize()
DF["is_released"] = ~(DF["release_date"] > _TODAY)   # tanggal kosong dianggap sudah rilis
_ID_TO_POS = {int(i): p for p, i in enumerate(DF["id"])}


# ----------------------------------------------------------------- util tampilan
def _jsonable(row: dict) -> dict:
    """Ubah NaN / NaT / numpy type menjadi tipe Python biasa agar aman di jsonify."""
    out = {}
    for k, v in row.items():
        if isinstance(v, pd.Timestamp) and not pd.isna(v):
            out[k] = v.strftime("%Y-%m-%d")
        elif v is None or v is pd.NA or (not isinstance(v, (str, bool)) and pd.isna(v)):
            out[k] = None
        elif isinstance(v, np.generic):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def _format(row: pd.Series, score=None, **extra) -> dict:
    d = _jsonable(row.to_dict())
    d["status"] = "Rilis" if row["is_released"] else "Coming soon"
    d["rating_display"] = f"{row['vote_average']:.1f}" if row["has_rating"] else "Belum ada rating"
    if score is not None:
        d["similarity"] = round(float(score) * 100, 1)
    d.update(extra)
    return d


def search_titles(keyword: str, limit: int = 10) -> list:
    """Autocomplete. regex=False agar karakter seperti ( [ tidak menyebabkan error."""
    keyword = (keyword or "").strip()
    if not keyword:
        return []
    mask = DF["title"].str.contains(keyword, case=False, na=False, regex=False)
    res = DF[mask].sort_values("popularity", ascending=False).head(limit)
    return [{"id": int(r.id), "title": r.title,
             "release_year": None if pd.isna(r.release_year) else int(r.release_year)}
            for r in res.itertuples()]


# ----------------------------------------------------------------- inti skor
def _score(text_cos, idx, z_q, lang_q, g_q):
    """Skor hibrida = bobot * (teks, profil angka, bahasa, genre)."""
    num = np.exp(-((Z_SIM[idx] - z_q) ** 2).sum(axis=1) / (2 * SIGMA ** 2))
    s = W["text"] * text_cos + W["numeric"] * num + W["language"] * (LANG[idx] == lang_q)
    s = s + W["genre"] * cosine_similarity(g_q, G[idx]).ravel()
    return s


def _rank_pool(t_vec, z_q, lang_q, g_q, exclude_pos=None):
    """Tahap 1: KNN teks -> kandidat (wajib ada kesamaan teks). Tahap 2: skor hibrida."""
    if t_vec.nnz == 0:                        # tanpa sinyal teks: seluruh katalog, hanya angka+bahasa
        idx, text_cos = np.arange(N), np.zeros(N)
    else:
        dist, ind = KNN_TEXT.kneighbors(t_vec, n_neighbors=min(POOL + 1, N))
        idx, text_cos = ind[0], 1.0 - dist[0]
        keep = text_cos > 1e-9
        idx, text_cos = idx[keep], text_cos[keep]
    if exclude_pos is not None:
        keep = idx != exclude_pos
        idx, text_cos = idx[keep], text_cos[keep]
    return idx, _score(text_cos, idx, z_q, lang_q, g_q)


def _catalog_query(pos):
    return T[pos], Z_SIM[pos], LANG[pos], G[pos]


# ----------------------------------------------------------------- rekomendasi katalog
def recommend(movie_id: int, mode: str = "knn", top_n: int = 6, exclude_upcoming: bool = False):
    """Return (film_terpilih, daftar_rekomendasi). (None, []) jika id tidak ditemukan."""
    pos = _ID_TO_POS.get(int(movie_id))
    if pos is None:
        return None, []

    selected = _format(DF.iloc[pos])
    ok = DF["is_released"].to_numpy() if exclude_upcoming else np.ones(N, dtype=bool)
    seg = CLUSTER[pos]

    if mode == "knn":
        idx, sc = _rank_pool(*_catalog_query(pos), exclude_pos=pos)
        idx, sc = idx[ok[idx]], sc[ok[idx]]
        order = np.argsort(-sc)[:top_n]
        return selected, [_format(DF.iloc[idx[o]], sc[o]) for o in order]

    if mode == "cluster":
        cand = np.where((CLUSTER == seg) & ok)[0]
        cand = cand[cand != pos]
        jarak = np.linalg.norm(Z_SEG[cand] - Z_SEG[pos], axis=1)       # jarak di ruang (popularitas, tanggal)
        idx = cand[np.argsort(jarak)[:top_n]]
        t_vec, z_q, lang_q, g_q = _catalog_query(pos)
        text_cos = (T[idx] @ t_vec.T).toarray().ravel()                 # info tambahan: kemiripan cerita
        sc = _score(text_cos, idx, z_q, lang_q, g_q)
        dist = np.linalg.norm(Z_SEG[idx] - Z_SEG[pos], axis=1)
        return selected, [_format(DF.iloc[i], s, trend_distance=round(float(d), 3))
                          for i, s, d in zip(idx, sc, dist)]

    raise ValueError("mode harus 'knn' atau 'cluster'")


# ----------------------------------------------------------------- rekomendasi atas website
def top_rated(limit: int = 6) -> list:
    """Top segmen by rating: peringkat 1 tiap segmen dulu, lalu peringkat 2, dan seterusnya."""
    sub = DF[DF["has_rating"] & DF["is_released"]]
    sub = sub.sort_values(["weighted_rating", "popularity"], ascending=False)
    sub = sub.assign(peringkat=sub.groupby("cluster").cumcount() + 1)
    sub = sub.sort_values(["peringkat", "weighted_rating"], ascending=[True, False]).head(limit)
    return [_format(r) for _, r in sub.iterrows()]
