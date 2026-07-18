# Movie Rating Prediction with Python

A regression-based machine-learning project that predicts IMDb ratings for
Indian movies using year, duration, genre, votes, director, and lead actors.

## Objective

Analyze historical Indian movie data and train regression models that estimate
a movie's IMDb rating.

Dataset: [IMDb India Movies on Kaggle](https://www.kaggle.com/datasets/adrianmcmahon/imdb-india-movies)

## Dataset

- 15,509 original movie records
- 10 original columns
- Target variable: `Rating`
- Features include year, duration, genre, votes, director, and actors

## Preprocessing

The notebook removes exact duplicates, cleans year and duration values,
converts vote counts to numbers, handles missing categories, creates
`LogVotes`, `PrimaryGenre`, and `GenreCount`, and keeps preprocessing inside
the saved scikit-learn pipeline.

Model inputs: `Year`, `Duration`, `Votes`, `LogVotes`, `GenreCount`, `Genre`, `PrimaryGenre`, `Director`, `Actor 1`, `Actor 2`, `Actor 3`.

## Models

- Mean Baseline
- Ridge Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- Extra Trees Regressor

## Results

**Selected model:** Extra Trees

- Training rows: **6335**
- Testing rows: **1584**
- Test MAE: **0.8176**
- Test RMSE: **1.0793**
- Test R²: **0.3734**

Lower MAE and RMSE are better. Higher R² is better.

| Model | MAE | RMSE | R² | Training time (s) |
| --- | --- | --- | --- | --- |
| Extra Trees | 0.8176 | 1.0793 | 0.3734 | 1.85 |
| Gradient Boosting | 0.8324 | 1.0965 | 0.3533 | 4.07 |
| Random Forest | 0.8337 | 1.1033 | 0.3453 | 3.94 |
| Ridge Regression | 0.8811 | 1.1377 | 0.3038 | 0.17 |
| Mean Baseline | 1.1072 | 1.3645 | -0.0015 | 0.11 |

## Important features

- **Year**: 0.2274
- **LogVotes**: 0.1464
- **Genre**: 0.0933
- **Votes**: 0.0859
- **Actor 1**: 0.0710

## Visualizations

### Rating distribution

![Rating distribution](graphs/01_rating_distribution.png)

### Votes versus rating

![Votes versus rating](graphs/03_votes_vs_rating.png)

### Model comparison by MAE

![Model comparison by MAE](graphs/06_model_comparison_mae.png)

### Model comparison by R²

![Model comparison by R²](graphs/07_model_comparison_r2.png)

### Actual versus predicted ratings

![Actual versus predicted ratings](graphs/08_actual_vs_predicted.png)

### Residual plot

![Residual plot](graphs/09_residual_plot.png)

### Feature importance

![Feature importance](graphs/10_feature_importance.png)

## Project structure

```text
movie-rating-prediction/
├── notebook/
├── model/
├── outputs/
├── graphs/
├── src/
├── README.md
├── requirements.txt
├── .gitignore
└── PROJECT_STRUCTURE.txt
```

## Run the notebook

1. Open Kaggle and attach the IMDb India Movies dataset.
2. Import the notebook from `notebook/`.
3. Use a CPU session.
4. Select **Run All**.

## Run a local prediction

```bash
pip install -r requirements.txt
```

Windows Command Prompt example:

```bash
python src/predict.py ^
  --year 2022 ^
  --duration 135 ^
  --genre "Drama, Thriller" ^
  --votes 25000 ^
  --director "Unknown" ^
  --actor-1 "Unknown" ^
  --actor-2 "Unknown" ^
  --actor-3 "Unknown"
```

## Metrics

- **MAE:** Average absolute prediction error.
- **RMSE:** Penalizes larger errors more strongly.
- **R²:** Measures how much rating variation the model explains.

## Limitations

Ratings are subjective and can depend on factors missing from the dataset,
including screenplay quality, marketing, reviews, release conditions, and
audience taste.

## Technologies

Python, pandas, NumPy, Matplotlib, scikit-learn, joblib, Jupyter, and Kaggle.
