# Lichess Blitz Chess Analytics and Outcome Prediction

**Author:** Victor Chen  
**Course:** CIS 9760 — Big Data Technologies  
**Project date:** May 16, 2025

## Project Overview

This project explores how player ratings, openings, time controls, and game characteristics relate to the outcomes of online blitz chess games. It brings together cloud data storage, exploratory analysis, feature engineering, and machine learning to classify whether the White player wins.

Historical Lichess games are acquired from Kaggle in Portable Game Notation (PGN) format and stored in Google Cloud Storage. Python and pandas convert the game records into structured data, while PySpark and Spark MLlib support feature engineering and Random Forest modeling on Google Cloud Dataproc. Matplotlib and Seaborn visualizations present rating distributions, outcome patterns, and model results.

The project connects a personal interest in chess with practical experience building a cloud-based analytical workflow. The implemented model uses completed-game attributes, so its results describe historical game classification rather than validated predictions made before a game begins.

## Analytics Questions

- How do player ratings and rating differences relate to White wins, Black wins, and draws?
- Which openings are most common in the analyzed sample?
- How accurately can a Random Forest classify White wins using selected game attributes?
- Which numeric features contribute most to the fitted model?

## Data Source

| Dataset | Scope | Record Grain |
| --- | --- | --- |
| [Lichess Blitz Subsample on Kaggle](https://www.kaggle.com/datasets/naddleman/lichess-blitz-subsample) | A subsample of historical blitz games played on Lichess | One chess game |

PGN records contain player names, ratings, results, opening information, time controls, termination details, timestamps, and moves. The included EDA script selects the first matching January 2013 PGN file; its results should not be interpreted as analysis of the entire Kaggle collection.

The prediction target is derived from the game result:

| Label | Meaning | PGN Result |
| --- | --- | --- |
| `1` | White wins | `1-0` |
| `0` | White does not win | Black win (`0-1`) or draw (`1/2-1/2`) |

The training code assigns `0` to any result other than `1-0`.

## Technologies and Data Pipeline

| Stage | Tools | Purpose |
| --- | --- | --- |
| Acquire | Kaggle, curl, Google Cloud VM | Download and extract PGN files in the cloud |
| Store | Google Cloud Storage | Organize raw data, processed data, code, and model artifacts |
| Parse and explore | Python, python-chess, pandas | Convert PGN into game records and examine distributions and missing values |
| Clean | pandas, Parquet | Standardize columns, remove unused fields, and prepare structured data |
| Engineer features | PySpark, Dataproc | Encode categories and assemble and scale model inputs |
| Train and evaluate | Spark MLlib | Tune a Random Forest and evaluate classification accuracy |
| Visualize | Matplotlib, Seaborn, scikit-learn | Present game patterns, predictions, and numeric feature importance |

### Pipeline Architecture

```mermaid
flowchart LR
    A["Kaggle PGN files"] --> B["GCS landing/"]
    B --> C["Python parsing and EDA"]
    C --> D["pandas cleaning"]
    D -. "Manual file handoff" .-> E["GCS cleaned/ Parquet"]
    E --> F["Spark feature engineering"]
    F --> G["Random Forest training and evaluation"]
    G --> H["GCS trusted/ features and predictions"]
    G --> I["GCS models/ model and accuracy"]
    H --> J["Analysis and visualization"]
    I --> J
```

The diagram summarizes the documented workflow. The repository preserves individual scripts; the local cleaning output and cloud training input require a manual handoff.

### Cloud Storage Organization

| Folder | Purpose |
| --- | --- |
| `landing/` | Raw PGN files |
| `cleaned/` | Cleaned game records for modeling |
| `trusted/` | Transformed data, including engineered features and predictions |
| `code/` | Project code |
| `models/` | Saved model and evaluation results |

<details>
<summary>View the original Cloud Storage landing-zone screenshot</summary>

![Google Cloud Storage bucket containing the project's raw PGN files](docs/original_image_09.png)

</details>

## Project Modules

| Module | File | Responsibility |
| --- | --- | --- |
| Data acquisition | [`setup_gcp.sh`](scripts/setup_gcp.sh) | Download the Kaggle archive, create the bucket, and upload PGN files |
| Compute setup | [`create_dataproc_cluster.sh`](scripts/create_dataproc_cluster.sh) | Record the Dataproc configuration with one master and two workers |
| Exploratory analysis | [`eda.py`](src/eda.py) | Parse PGN headers and moves; generate numeric summaries, categorical summaries, and plots |
| Data preparation | [`preprocess.py`](src/preprocess.py) | Normalize column names, remove usernames and timestamps, drop missing values, and write local Parquet |
| Feature engineering and modeling | [`train.py`](src/train.py) | Build the Spark pipeline, tune the classifier, evaluate it, and save artifacts to GCS |
| Results visualization | [`visualize.py`](src/visualize.py) | Read saved predictions and model artifacts to generate five analysis charts |

## Feature Engineering and Modeling

The cleaning code removes `White`, `Black`, `UTCDate`, and `UTCTime`, standardizes column names, drops rows containing missing values, and converts the retained fields to numeric or categorical types.

| Feature Type | Columns | Processing |
| --- | --- | --- |
| Player ratings | `whiteelo`, `blackelo` | Numeric inputs to the feature vector |
| Game length | `nummoves` | Count of individual player moves (plies) |
| Opening information | `eco`, `opening` | StringIndexer and OneHotEncoder |
| Game settings and ending | `timecontrol`, `termination` | StringIndexer and OneHotEncoder |
| Target | `result` → `label` | White win = `1`; otherwise = `0` |

VectorAssembler combines the encoded categories and numeric fields. StandardScaler scales the assembled vector before classification. Elo difference is calculated for visualization; it is not a separate input feature in the training script.

| Training Setting | Configuration |
| --- | --- |
| Classifier | Spark MLlib Random Forest |
| Training/test split | 80% / 20% |
| Split and classifier seed | `42` |
| Cross-validation | Three folds |
| Number of trees tested | `20`, `50` |
| Maximum depths tested | `5`, `10` |
| Parameter combinations | Four |
| Evaluation metric | Accuracy |

The training script evaluates predictions on the test split, saves the fitted pipeline and accuracy output to `models/`, and writes transformed records for the full dataset to `trusted/`.

## Results and Visualizations

The original report states **57.58% classification accuracy**, rounded to **57.6%** in its conclusion. The figures below are the original project outputs already included in this repository.

| Visualization | Purpose |
| --- | --- |
| [Player Elo distributions](docs/original_image_08.png) | Compare White and Black player ratings |
| [Game outcome distribution](docs/original_image_05.png) | Examine the balance between White wins and other outcomes |
| [Most common openings](docs/original_image_04.png) | Identify frequently played openings in the analyzed sample |
| [Elo difference by outcome](docs/original_image_06.png) | Compare rating advantages across outcome classes |
| [Confusion matrix](docs/original_image_01.png) | Inspect correct predictions and classification errors |
| [Numeric feature importance](docs/original_image_07.png) | Compare the contributions of ratings and game length |

### Player Ratings and Game Outcomes

![Overlaid distributions of White and Black Elo ratings](docs/original_image_08.png)

White and Black ratings follow broadly similar distributions. The report describes White players as slightly higher rated on average in the analyzed sample.

![Distribution of White wins versus Black wins and draws combined](docs/original_image_05.png)

White wins and other outcomes are nearly balanced in the displayed sample. Draws are grouped with Black wins for the binary classification task.

### Opening Patterns

![Ten most common openings in the analyzed PGN sample](docs/original_image_04.png)

Van't Kruijs Opening is the most frequent opening in the displayed sample, followed by Owen Defense. This chart describes opening frequency; it does not establish which opening has the highest win rate.

### Rating Advantage and Outcome

![White minus Black Elo rating difference grouped by game outcome](docs/original_image_06.png)

White wins generally coincide with a more positive White-minus-Black Elo difference. The overlapping distributions show that a rating advantage does not determine every result.

### Classification Results

![Confusion matrix with 190 and 185 correct classifications and 37 and 50 errors](docs/original_image_01.png)

The displayed matrix contains 375 correct classifications out of 462 games, equivalent to **81.17%** for those displayed predictions. This differs from the report's **57.58%** accuracy. The scripts calculate accuracy on the held-out test split but generate the confusion matrix from full-dataset predictions, including training records. These outputs are therefore not directly comparable, and the matrix should not be presented as held-out test performance.

### Numeric Feature Importance

![Random Forest importance scores for Black Elo, White Elo, and number of moves](docs/original_image_07.png)

Among the three numeric features shown, Black Elo has the highest importance, followed by White Elo and game length. The chart excludes encoded categorical features, so it is not a ranking of every model input.

## Findings

- **Rating differences align with outcomes.** White wins tend to occur when White has a larger rating advantage, consistent with player strength contributing to game results.
- **The displayed outcome classes are nearly balanced.** White wins and non-White wins have similar representation in the analyzed sample.
- **Player ratings contribute to the fitted model.** Both Elo fields rank above game length among the numeric features displayed.
- **The reported accuracy requires context.** The report records 57.58%, while the confusion matrix represents a different evaluation population. The project demonstrates the modeling workflow, but these figures do not establish pregame prediction quality.

## Limitations and Follow-Up Analysis

The analysis uses a selected historical sample. The included EDA code reads only the first matching January 2013 file, and the report documents difficulty writing the cleaned Parquet data during the cleaning milestone. The standalone cleaning script assumes an existing dataframe and writes a different filename from the cloud input expected by training, so the repository does not yet provide an unattended end-to-end run.

Total game length and termination are known after a game finishes. A model intended for pregame prediction would need to exclude those fields; an early-game model would need features restricted to a defined point in the game.

Follow-up work includes:

1. Evaluating all performance measures on the same held-out test set and comparing against a simple baseline.
2. Connecting parsing, cleaning, and cloud uploads into a reproducible workflow.
3. Expanding analysis across additional months and testing performance on later games.
4. Incorporating move-level information, time usage, and player behavior with a clearly defined prediction time.
5. Comparing alternative models and inspecting categorical as well as numeric feature importance.

## Acknowledgments

PGN parsing and exploratory analysis were adapted from the sample notebooks `python_eda_functions_20250331` and `Amazon_Reviews_EDA_Python_20250331`, along with chess PGN code shared by Professor Holowczak. Feature engineering and modeling were adapted from the sample notebook `Amazon_Reviews_Feature_Engineering_20250506`, also shared by Professor Holowczak.

## Project Report

[Read the original project report](docs/original_project_report.pdf)
