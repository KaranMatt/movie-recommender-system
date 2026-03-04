# Movie Recommendation System

A simple content-based movie recommender built with TF-IDF and Cosine Similarity on the TMDB 10K dataset. The goal of this project is to recommend movies similar to a given title — keeping the approach straightforward and interpretable without overcomplicating the scoring logic.

---

## Project Structure

```
├── data/
│   └── tmdb_10k_2026.csv    # TMDB dataset
├── Movie Recommendation System.ipynb
└── README.md
```

---

## Dataset

**Source:** TMDB (The Movie Database) &nbsp;|&nbsp; **Size:** 10,000 movies

| Column | Description |
|---|---|
| `title` | Movie title |
| `genre_ids` | TMDB numeric genre IDs |
| `overview` | Plot summary |
| `popularity` | TMDB popularity score |
| `vote_average` | Average user rating (0–10) |
| `vote_count` | Number of votes |
| `release_date` | Release date |
| `original_language` | Language code (e.g. `en`) |

---

## How It Works

The pipeline runs in four steps:

**1. Data Cleaning**
- Drops the redundant auto-generated index column
- Fills 2 missing `overview` values with empty strings to prevent vectorizer errors

**2. Genre Mapping**
- TMDB stores genres as numeric IDs (e.g. `18` → `Drama`, `80` → `Crime`)
- A dictionary maps all 19 TMDB genre codes to readable names
- `translate_genre()` safely handles both `list` and `string` representations of genre IDs

**3. Content Construction**
- Concatenates `title + genre_name + overview` into a single `content` column per movie
- This gives the TF-IDF vectorizer one rich text field to work with

**4. TF-IDF + Cosine Similarity**
- The `content` column is vectorized using TF-IDF
- A cosine similarity matrix is computed across all 10,000 movies
- At query time, the row for the input movie is extracted, sorted by similarity, and the top-N results are returned

---

## Parameter Selection

### `TfidfVectorizer`

```python
TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=20000)
```

| Parameter | Value | Why |
|---|---|---|
| `stop_words` | `'english'` | Removes noise words like *the*, *is*, *a* that carry no meaning |
| `ngram_range` | `(1, 2)` | Captures single words **and** two-word phrases — phrases like *serial killer* or *space exploration* carry more semantic weight than individual words alone |
| `max_features` | `20000` | Caps vocabulary size to control memory; uncapped vocabulary on 10K movies can exceed 100K tokens, most of which are rare and unhelpful |

### `get_recommendations()`

```python
def get_recommendations(title, num=5):
```

| Parameter | Value | Why |
|---|---|---|
| `num` | `5` (default) | Returns a concise, readable result; caller can increase freely |
| Output columns | `title, genre_name, popularity, vote_average` | `popularity` and `vote_average` are shown as **informational context** only — they help the user judge result quality but do not influence the ranking |
| Sort order | `popularity` (descending) | Among the top-N similar movies, more popular ones are surfaced first as a simple, transparent tiebreaker |

> **Design note:** `popularity` and `vote_average` are intentionally kept out of the similarity scoring. This keeps the recommendation logic simple and explainable — results are driven purely by content, and the quality metrics are shown alongside for the user's reference.

---

## Usage

**1. Install dependencies**
```bash
pip install pandas numpy scikit-learn
```

**2. Place the dataset**
```
data/tmdb_10k_2026.csv
```

**3. Run the notebook top to bottom**

**4. Get recommendations**
```python
get_recommendations('godfather')        # Top 5 (default)
get_recommendations('godfather', num=10) # Top 10
```

**Sample output:**
```
                   title           genre_name  popularity  vote_average
   The Godfather Part II          Drama Crime     17.594         8.571
  The Godfather Part III     Crime Drama Thriller  10.618         7.419
              Blood Ties     Thriller Crime Drama   2.092         6.129
              Proud Mary    Thriller Action Crime   1.983         5.510
    7 Women and a Murder    Comedy Mystery Crime   1.256         5.527
```

---

## Pros

- **No user data needed.** Works without any user history or interaction logs — cold-start friendly.
- **Transparent and interpretable.** Every recommendation is explainable: results are driven by shared genre and plot keywords.
- **Phrase-aware similarity.** `ngram_range=(1,2)` means the model understands contextual phrases, not just isolated words.
- **Quality visible in output.** `vote_average` and `popularity` are shown alongside results so the user can make informed decisions.
- **Robust genre handling.** `translate_genre()` handles both list and string inputs and covers all 19 TMDB genre IDs.

---

## Limitations

- **No personalisation.** Two users querying the same movie get identical results regardless of their broader taste.
- **Overview-dependent quality.** Short, vague, or missing plot overviews produce weaker similarity scores.
- **English-biased preprocessing.** `stop_words='english'` is not optimal for non-English movie overviews.
- **Scalability.** A full `10,000 × 10,000` cosine similarity matrix is computed at startup (~800MB in float64). This approach does not scale beyond ~50K movies without approximate nearest-neighbour methods (e.g. FAISS).
- **Popularity ≠ relevance.** Sorting by `popularity` as a tiebreaker can occasionally surface a more popular but less thematically relevant movie over a niche but closer match.

---

## Future Implementations

- **Hybrid Scoring.** Incorporate `vote_average` and `popularity` directly into the ranking formula using a weighted blend with cosine similarity, so quality influences results rather than just being displayed.
- **Collaborative Filtering.** Combine content-based recommendations with user rating data to personalise results based on what similar users have enjoyed.
- **Semantic Similarity.** Replace TF-IDF with sentence embeddings (e.g. `sentence-transformers`) to capture deeper semantic meaning in plot overviews beyond keyword overlap.
- **Approximate Nearest Neighbours.** Swap the full cosine similarity matrix for a library like FAISS to make the system scalable beyond 10K movies without the memory overhead.
- **Multilingual Support.** Extend preprocessing to handle non-English overviews properly, using language-aware stop word lists or multilingual embeddings.
- **Web Interface.** Build a simple front-end using Streamlit or Flask so users can query recommendations interactively without running the notebook.

---

## Built With

- Python 3.11
- pandas, numpy
- scikit-learn (TfidfVectorizer, cosine_similarity)
