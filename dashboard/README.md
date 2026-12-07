# HOF Predictor: the QB Hall of Fame dashboard

An interactive Plotly Dash app built on `data/post/qb_careers.csv` (one row per QB career, 206 careers).
It reproduces the team's two models from the `models/` notebooks in four tabs, each at its own URL.

| Tab | URL | What it shows |
|---|---|---|
| **Data overview** | `/` | Every career on one timeline, the counts by status and debut decade, the top 10 for any statistic, and the full table of all 206 quarterbacks with search, a status filter, sorting and per-column filters. |
| **EDA & clustering** | `/eda` | How the median Hall of Famer compares with the median eligible quarterback who was not inducted; six rate stats by debut decade (every QB plus the decade median) and how much each median changed from the 1970s to the 2020s; a blue header opening the clustering section with each archetype's size, induction rate and a radial bar chart of every career (one bar per QB, clockwise by debut year, length = seasons played, colour = archetype, a bead for Hall of Famers); a scatter plot of any two statistics; the K-means archetypes from `clustering.ipynb` (k = 4, 8 features): box plots of each standardized stat by archetype, the WCSS & silhouette plots used to choose k, a profile of each archetype, and grouped bars of the archetype mix by era, playoff tier or status (with group sizes); the Model Correlation Matrix. |
| **Model** | `/model` | The final ridge logistic regression from `logistic_model.ipynb` (61 standardized features from `qb_careers_rates.csv`, threshold 0.3). 120 of the 150 eligible quarterbacks train it and 30 are held out: 5-fold cross-validated probabilities for the training set with an adjustable threshold, accuracy, precision and recall, a confusion matrix, the largest misses, the coefficients, and scores for the quarterbacks not yet eligible. |
| **Player lookup** | `/lookup` | Starts blank. Pick any quarterback to see his probability from the final model (cross-validated, held-out or, if not yet eligible, from the model fit on the training set), his status and archetype, his percentile on 10 statistics against the Hall of Fame median, and the five most similar careers. A form below scores any stat line you type in: it starts from the selected player (or the median eligible quarterback), recomputes the per-game, per-season and rate statistics the model uses, and shows the change in probability. |

The model code is in `qb_models.py`, the chart colors and shared Plotly layout in `theme.py`, and the layout and
callbacks in `app.py`. Switching tabs runs in the browser (a clientside callback shows the page for the current
URL), so it needs no round trip to the server. `assets/style.css` is the page design: Pantone P 3-9 C oat, P 104-8 C
blue and P 73-7 C pink, with Big Shoulders Display and Archivo from Google Fonts.

## Run locally

From the repo root:

```bash
pip install -r dashboard/requirements.txt
python dashboard/app.py
```

Open http://127.0.0.1:8050. The page needs Dash 4 (its CSS styles Dash 4's dropdown, slider and radio-button markup).
`DASH_DEBUG=0` hides Dash's dev-tools badge, and `PORT` changes the port.

## Deploy

GitHub Pages serves only static files, so it can't run a Dash app, which needs a Python server.
You can deploy straight from this GitHub repo on a free host such as [Render](https://render.com):

- **Root directory:** `dashboard`
- **Build command:** `pip install -r requirements.txt`
- **Start command:** `gunicorn app:server`

The app reads `../data/post/qb_careers.csv`, relative to `app.py`, so deploy the whole repo.
