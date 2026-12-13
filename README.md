# Predicting NBA Playoff Teams

A group machine learning project that uses historical NBA team statistics to predict which teams make the playoffs, then applies the trained model to the 2026 season. As an extension, we also test whether the same approach can pick out the league champion.

Everything lives in one notebook: [`Team_NBA_updated.ipynb`](Team_NBA_updated.ipynb).

## Team

| Member | Role |
|---|---|
| Ran (Samuel) Zheng | Introduction, data cleaning, model training and analysis |
| Jinxiang Xiong | Model training and analysis |
| Bradley Geiersbach | Model refinement (combining the two datasets), 2026 prediction |
| Jinhwan Kim | Summary and champion-prediction extension |

## Project Overview

- **Task:** binary classification. Given a team's season stats, predict whether it makes the playoffs (1) or not (0).
- **Training data:** team seasons from 1980 to 2024.
- **Final test:** the 2026 season, held out of training entirely.
- **Extension:** among playoff teams, predict the champion (a very rare positive class).

## Data

| Dataset | Used for |
|---|---|
| `Team Totals.csv`, from the Kaggle NBA/ABA/BAA stats dataset ([link](https://www.kaggle.com/datasets/rodneycarroll78/nba-stats-1980-2024?select=Team+Totals.csv)) | First round of models (team's own stats: shooting percentages, rebounds, assists, turnovers, etc.) |
| `Offense and Defense df Copy.csv` | Second round: adds opponent stats per game |
| `2026 actual datav2.csv` | 2026 season stats for the final prediction |
| Champions table (embedded in the notebook) | Labels for the championship extension, 1980 to 2025 |

The CSV files are not downloaded automatically. Get the first one from Kaggle (the notebook uses `kagglehub`) and place all CSVs next to the notebook.

**Cleaning:** rows with missing values were dropped (all of them are pre-1980 seasons), the target column `playoffs` was converted from TRUE/FALSE to 1/0, and 2026 was removed from training.

## Methods

1. **Baseline models** on team stats: Logistic Regression, KNN, Random Forest, Gradient Boosting.
2. **Added opponent stats** and engineered features: `pts_per_game`, `net_rating`, `fg_pct_diff`, `ast_to_tov`.
3. **Dimensionality reduction comparison:** PCA, LDA, t-SNE, UMAP. Only LDA separated the two classes clearly.
4. **Feature selection with LDA weights:** a small-weight threshold cut the feature set from 50 to 20.
5. **Retrained** Logistic Regression, Random Forest and Gradient Boosting on the reduced features.
6. **2026 prediction** with the best model (Gradient Boosting), reported as playoff probability and ranked within each conference.
7. **Champion extension:** same pipeline on playoff teams only, evaluated on Recall because only one team wins per year.

## Results

**Playoff prediction (combined dataset, reduced features, test accuracy):**

| Model | Accuracy |
|---|---|
| Logistic Regression | 0.869 |
| Random Forest | 0.889 |
| **Gradient Boosting** | **0.915** |

The first-round models (team stats only) landed roughly between 73% and 85% accuracy, which is why we added opponent stats. 5-fold cross-validation on the baseline Logistic Regression ranged from about 0.70 to 0.85, so those early results were fairly unstable.

**2026 prediction (Gradient Boosting):** the highest playoff probabilities went to the San Antonio Spurs, Minnesota Timberwolves, Oklahoma City Thunder, Miami Heat and Toronto Raptors. The full Eastern and Western Conference top-10 lists are at the end of the notebook. The team-level results matched what we found when checking real-world standings.

**Champion prediction (playoff teams only):**

| Model | Accuracy | Recall |
|---|---|---|
| **Logistic Regression** (balanced class weights) | 0.804 | **0.923** |
| Random Forest | 0.936 | 0.000 |
| Gradient Boosting | 0.941 | 0.308 |

Accuracy is misleading here, since predicting "not champion" for everyone is already about 94% accurate. Logistic Regression was the only model that reliably caught actual champions, at the cost of many false positives.

## How to Run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn umap-learn kagglehub pymongo
jupyter notebook Team_NBA_updated.ipynb
```

Notes:
- The notebook inserts the raw team data into a local **MongoDB** (`localhost:27017`) in an early cell. This step is not needed for the modeling, so you can skip those cells if you don't have MongoDB installed.
- Place `Team Totals.csv`, `Offense and Defense df Copy.csv` and `2026 actual datav2.csv` in the same folder as the notebook before running.

## Limitations and Future Work

- The 2026 prediction uses in-season stats, so it describes how a team has played so far, not a forecast of future games.
- Conference assignment is done with a hard-coded list of Eastern teams (everything else is treated as Western).
- The champion model has very few positive examples (one per season), so its results are noisy.
- Future work: understand which model suits which scenario, tune hyperparameters, and add player-level or schedule data.

## Acknowledgments

Data from Kaggle (NBA/ABA/BAA stats). Built as a group project; see the notebook for each member's section.
