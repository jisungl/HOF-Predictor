# QB Hall of Fame Dashboard

An interactive Plotly Dash app built on `data/post/qb_careers.csv` (one row per QB career).
It reproduces the team's two models from the `models/` notebooks.

| Tab | What it shows |
|---|---|
| **Explore Data & Clustering** | Filter by debut era, playoff tier, archetype, and HOF status. Plot any two stats against each other (Hall of Famers are ringed), see one stat's distribution by group, a top 10 for any stat, a correlation matrix, and the full data table. The **QB archetypes** section shows the K-means model from `clustering.ipynb` (k = 4, 8 features): the plots used to choose K, each cluster's profile, the HOF rate per archetype, cross-tabs by era, playoff tier, and status, and a member list for each archetype. |
| **Logistic Regression** | The model from `logistic_model.ipynb`: 49 standardized features, trained on HOF-eligible QBs. It shows the baseline, 5-fold cross-validated metrics with an adjustable threshold, a confusion matrix, a ROC curve, test results on QBs who aren't eligible yet (scored against the team's list of likely future Hall of Famers), coefficients, and a player lookup. |

The model code is in `qb_models.py`. The layout and callbacks are in `app.py`.

## Run locally

From the repo root:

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

The app reads `../data/post/qb_careers.csv`, relative to `app.py`, so deploy the whole repo.
