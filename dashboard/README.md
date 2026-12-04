# QB Hall of Fame Dashboard

An interactive Plotly Dash app built on `data/post/qb_careers.csv` (one row per QB career).

| Tab | What it does |
|---|---|
| **1 · Explore Data** | Filter by debut era, playoff tier, and HOF status. Scatter any two stats, compare a stat between Hall of Famers and everyone else, see the top 10 for any stat and a correlation matrix, and browse a sortable, filterable table. |
| **2 · Logistic Regression** | Choose features, the regularization strength C, the class weighting, and the decision threshold. The model trains on HOF-eligible QBs and reports 5-fold cross-validated ROC AUC, accuracy, precision, recall, and F1, with a ROC curve, a confusion matrix, and coefficients. It then scores QBs who are not yet eligible. |
| **3 · Clustering** | K-Means (k = 2–8) on the stats you choose, shown in PCA space, with an elbow plot and silhouette score, a z-score profile of each cluster, the HOF rate per cluster, and the members of each cluster. |

## Run locally

```bash
pip install -r dashboard/requirements.txt
python dashboard/app.py
```

Open http://127.0.0.1:8050.

## Deploy

GitHub Pages serves only static files, so it can't run a Dash app, which needs a Python server.
You can deploy straight from this GitHub repo on a free host such as [Render](https://render.com):

- **Root directory:** `dashboard`
- **Build command:** `pip install -r requirements.txt`
- **Start command:** `gunicorn app:server`

The app reads the CSV at `../data/post/qb_careers.csv`, relative to `app.py`, so deploy the whole repo.
