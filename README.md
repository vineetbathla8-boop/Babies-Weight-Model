# Babies-Weight-Model

A small end-to-end ML project — trains a regression model on a classic babies dataset and predicts a baby's birth weight (in ounces) based on the mother's stats and pregnancy details. There's a Flask app on top so you can actually punch in numbers on a webpage and get a prediction back instead of running it from a notebook.

## What's in here

```
Babies-Weight-Model/
├── dataset/
│   └── babies.csv          # the raw data used for training
├── model_training.ipynb    # all the EDA + model training happens here
├── models/
│   └── model.pkl            # the trained model, pickled
├── templates/
│   └── index.html           # the form + result page
├── app.py                   # flask app that serves the form and does the prediction
└── requirements.txt
```

## The dataset

`dataset/babies.csv` has these columns:

- `case` — just a row id, doesn't mean anything, dropped before training
- `bwt` — birth weight in ounces (this is the target, what we're predicting)
- `gestation` — length of pregnancy in days
- `parity` — 0 or 1, whether this was the mother's first pregnancy or not
- `age` — mother's age
- `height` — mother's height
- `weight` — mother's weight
- `smoke` — whether the mother smokes (0/1)

Some rows had `NA` values (mostly in gestation), those get dropped with `df.dropna()` rather than trying to impute anything. Dataset was fine on duplicates, checked with `df.duplicated().sum()`.

## Notebook walkthrough (`model_training.ipynb`)

The notebook is basically the whole story of how the model came to be:

1. **Load + clean** — read the csv, check shape/info/describe, drop nulls, drop the `case` column since it's just an id.
2. **EDA** — scatter plots of `bwt` against `gestation`, `weight`, `height`, `age` to eyeball which features actually seem to matter. Gestation and mother's weight show a visible trend, height doesn't really show much of a relationship (there's literally a plot titled that says as much). Also looked at value counts for `smoke` and `parity` since those are more categorical in nature, and did a correlation heatmap with seaborn over the whole dataframe to sanity check everything at once.
3. **Split** — `train_test_split` with an 80/20 split, no random_state set so results shift a bit run to run.
4. **Modeling** — three models tried side by side: plain `LinearRegression`, `Lasso`, and `Ridge`, all from sklearn, all trained on the same split with default hyperparameters (no tuning/grid search here).
5. **Evaluation** — compared them on R², MSE and RMSE. Numbers came out around:

   | Model | R² | RMSE |
   |---|---|---|
   | Linear Regression | ~0.25 | ~17.3 |
   | Lasso | ~0.22 | ~17.6 |
   | Ridge | ~0.25 | ~17.3 |

   Linear Regression and Ridge are basically neck and neck and both do a bit better than Lasso, so plain Linear Regression is what got saved. Worth being upfront that an R² around 0.25 isn't amazing — this dataset just doesn't have a ton of predictive signal in it, gestation and mother's weight carry most of the story and the rest is noise.
6. **Save the model** — `pickle.dump` straight into `models/model.pkl`, then a quick reload + test prediction with a made-up sample row just to confirm it works end to end.

No feature scaling, no cross-validation, no pipeline object — it's a straightforward "clean data → fit → pick the best of three → pickle it" flow.

## The web app (`app.py`)

Plain Flask, two routes:

- `GET /` — just renders `templates/index.html`, the form page.
- `POST /prediction` — reads the form fields (`gestation`, `parity`, `age`, `height`, `weight`, `smoke`), casts everything to float, wraps it into a single-row pandas DataFrame (has to match the column names/order the model was trained on), loads `models/model.pkl` fresh off disk, runs `.predict()`, rounds the result to 2 decimals, and renders the same page back with the prediction filled in.

Small thing worth noting: the model file gets opened and loaded inside the route itself, on every single request, instead of once at startup. Works fine for a small pickle file like this, just not how you'd want to do it if this were getting real traffic.

`templates/index.html` is a single self-contained page (styles inline, no separate CSS file) with a form for all six inputs and a note under the result reminding you that 1 ounce ≈ 28 grams, since the prediction comes out in ounces and most people think in grams/kg.

## Running it locally

```bash
pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:5000/` in your browser, fill in the form, hit predict.

If you want to retrain the model yourself, open `model_training.ipynb`, run it top to bottom, it'll overwrite `models/model.pkl` at the end.

## Notes / things to improve later

- No `random_state` on the train/test split, so R²/RMSE will wobble a little each time the notebook is rerun.
- No hyperparameter tuning on Lasso/Ridge (both left at default alpha), so the comparison between the three models isn't fully fair yet.
- Model loading on every request in `app.py` should really be moved to module load time.
- No input validation beyond the HTML `min`/`max` on the form — the backend trusts whatever numbers come through.