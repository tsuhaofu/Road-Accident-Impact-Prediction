# Predicting the Impact of Road Accidents on Traffic Flow

This project focuses on enhancing urban transportation management by predicting the impact of traffic accidents on traffic flow. Utilizing advanced machine learning techniques, our goal is to develop a model capable of forecasting real-time traffic disruptions, ultimately improving road safety and minimizing congestion.

## Dataset
The primary dataset used is the [US Accidents dataset](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents) from Kaggle, covering traffic accidents across 49 US states from February 2016 to March 2023. This dataset includes approximately 7.7 million records with 46 distinct features related to accident severity, weather conditions, geographical locations, and more.

The raw 7.7M-record file is not redistributed here. The processed splits the notebooks
consume are committed under `data/` — `Data_processed.csv` and
`US_Accidents_March23_sampled_500k.csv` via Git LFS, the train/test splits directly.

**The notebooks will not find them as checked out.** They were developed in Colab with
the CSVs uploaded into the session each time, so every data path is a bare filename that
resolves to the notebook's own directory rather than to `data/`. `neural network/NN.ipynb`
says so in its first code cell: *"Currently we need to manually import the csv files
every session."* Copy the data next to whichever notebook you want to run:

```bash
cp data/*.csv "linear models/"                    # or ensemble/ , or "neural network/"
cp data/US_Accidents_March23_sampled_500k.csv .   # for eda.ipynb, which reads from the root
```

`eda.ipynb` also writes the splits it generates to the repository root rather than to
`data/`, so running the pipeline end to end does not populate `data/` either.

## Notebooks
| Stage | Notebook |
|---|---|
| Exploration — **start here** | `eda.ipynb` |
| Linear models | `linear models/Logistic Regression.ipynb`, `linear models/SGD Classifier hinge.ipynb`, `linear models/SGD Classifier log_loss.ipynb` |
| K-nearest neighbours | `linear models/KNN 5.ipynb`, `KNN 10.ipynb`, `KNN 15.ipynb`, `KNN 20.ipynb` |
| Trees and bagging | `ensemble/RF_and_DT.ipynb` |
| Boosting and the final voting ensemble | `ensemble/Ensemble.ipynb` |
| Neural network | `neural network/NN.ipynb` |

Requirements: `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`,
`xgboost`, `lightgbm`, `catboost`, `imbalanced-learn`, `imbens`, `torch`, `tqdm`.

All eleven were run in Colab. Three store outputs with no execution counts at all
(`ensemble/Ensemble.ipynb`, `linear models/KNN 10.ipynb`, `linear models/KNN 15.ipynb`),
four have counts out of order, and three are clean. No notebook contains an error
output. The stored outputs are the genuine ones from those runs; nothing has been
re-run to tidy the numbering.

## Methods and Models
We explored various machine learning models to address the challenges posed by large and complex data, noise, and real-time changes in conditions. The models include:
- Linear Models (Logistic Regression, SGD)
- K-Nearest Neighbors (KNN)
- Decision Trees
- Ensemble Methods (Random Forest, XGBoost, LightGBM, CatBoost)
- Imbalanced Learning Techniques (Self-Paced Ensemble, Balanced Bagging)
- Deep Neural Networks with Batch Normalization (`nn.BatchNorm1d`)
- A final Voting ensemble combining the best models

## Results
The target is `Severity`, the dataset's own 1–4 rating of how much an accident disrupted
traffic — which is what connects this to the title.

Our best model, a soft-voting ensemble combining Bagging (decision-tree base), LightGBM,
XGBoost, Self-Paced Ensemble and Balanced Bagging, achieved an accuracy of 90% and a
macro-average F1-score of 0.70 on a held-out test set of 101,761 rows. Random Forest was
evaluated on its own and not selected for the ensemble.

The test set is heavily imbalanced — 78.5% class 1, 19.1% class 2, 1.4% class 3, 1.1%
class 0 — so the macro-average F1 is the figure worth reading. Per class, F1 runs from
0.94 on the majority class down to 0.36 on class 3.

![Confusion matrix for the voting ensemble](figures/voting-ensemble-confusion-matrix.png)
*Confusion matrix for the final soft-voting ensemble across the four severity classes.*

![Decision tree feature importances](figures/decision-tree-feature-importance.png)
*Feature importances from the tuned decision tree in `ensemble/RF_and_DT.ipynb`.
Street and Source dominate; the weather variables contribute almost nothing.*

![Correlation heatmap](figures/correlation-heatmap.png)
*Correlations among the numerical features. Severity's strongest single correlate is
the street frequency encoding at 0.28; the city, county and zipcode encodings are
correlated with each other at 0.58–0.65.*

## Conclusion and Future Work
The project successfully demonstrated the use of machine learning to predict traffic disruptions caused by road accidents. Future work could involve integrating geospatial or time-series data, refining models to better handle class imbalance, and developing a real-time accident risk prediction framework.


