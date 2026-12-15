# Wine Quality Prediction System

## 1. Project Overview
This is a Machine Learning Application that predicts the quality of wine based on its physio-chemical attributes. Using a Trained Random Forest Regressor, it will give an estimate of the quality score of the wine based on what the user enters.

This project showcases the use of Data Pre-processing, Regression Modelling, Model Evaluation and Deployment via an Interactive Streamlit Web Application.

## 2. Project Objectives

The primary goals are to:

- Analyze the correlation between physicochemical attributes and wine quality.
- Prepare the dataset for machine learning purposes.
- Train and test several regression models.
- Measure the performance of the models through regression metrics.
- Create an interactive program in which users can get their predictions about wine quality.

## 3. Dataset

The project uses the UCI Wine Quality Dataset, which consists of physicochemical features of both red and white wines along with their ratings.

Dataset source: https://archive.ics.uci.edu/dataset/186/wine+quality

The input variables include:

- Fixed acidity
- Volatile acidity
- Citric acid
- Residual sugar
- Chlorides
- Free and total sulfur dioxide
- Density
- pH
- Sulphates
- Alcohol
- Wine colour

The target variable is the wine quality rating.

## 4. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit
- Google Colab
- GitHub

## 5. Machine Learning Approach

The project follows a regression-based machine learning workflow:

1. Dataset loading and exploration.
2. Data cleaning and preprocessing.
3. Feature preparation.
4. Training and comparison of regression models.
5. Five-fold cross-validation.
6. Model selection based on cross-validation RMSE.
7. Final evaluation using an independent test dataset.
8. Saving the trained model for application deployment.

The evaluated algorithms were:

- Random Forest Regressor
- Gradient Boosting Regressor
- Linear Regression
- Dummy Regressor (baseline)

Reason for choosing Random Forest Regressor is because it has produced the least mean RMSE amongst all other models.

## 6. Model Evaluation Results

### Five-fold Cross-validation

| Model | Mean RMSE |
|---|---:|
| Random Forest | 0.6988 |
| Gradient Boosting | 0.7128 |
| Linear Regression | 0.7350 |
| Dummy Regressor | 0.8829 |

### Final Test-set Performance

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 0.5086 |
| Root Mean Squared Error (RMSE) | 0.6640 |
| R² Score | 0.4136 |

The performance of the Random Forest algorithm was superior to both the baseline and other algorithms considered in this analysis. Nevertheless, considering the value of the R² score, it can be concluded that the predictive power of the algorithm is not very strong.

## 7. Streamlit Application

It is possible for a user to input the physicochemical features of the wine, and the web application will give a quality prediction.

**Live application:**  
https://wine-quality-prediction-putwygft9cfnybc7jbg7n9.streamlit.app/

The application includes:

- Input fields for wine characteristics.
- A wine colour selection.
- An interactive prediction function.
- A predicted wine quality score.
- Model performance information.
- A project description.

It offers educational guesses and does not substitute for a professional wine tasting and laboratory test.

## 8. Repository Structure

```text
wine-quality-prediction/
│
├── app.py
├── requirements.txt
├── README.md
│
└── model/
    └── wine_quality_model.pkl
```

## 9. Installation and Execution

To run the application locally:

**Step 1: Clone the repository**

```bash
git clone https://github.com/Hitenmaher/wine-quality-prediction.git
```

**Step 2: Open the project directory**

```bash
cd wine-quality-prediction
```

**Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Run the Streamlit application**

```bash
streamlit run app.py
```

The application will open in your local browser.

## 10. Limitations and Future Improvements

Despite outperforming other models, some issues still persist:

- Based on the R2 value, the model shows that there is a considerable amount of variation in wine quality that is not captured by the existing predictors.
- Wine quality evaluation might be a subjective task for humans.
- Predictions are based on the data contained in the dataset and do not necessarily apply to all wines.
- The importance of features cannot show causality between the physicochemical attributes of wine and its quality.

Potential areas for improvement would include testing more machine learning algorithms, parameter tuning, analysis of erroneous predictions and exploration of more relevant attributes.

## 11. Conclusion

This study showcases an example of employing machine learning regression algorithms to predict the quality of wines based on their physicochemical properties. Among different models used for the task, the Random Forest Regressor had the best result by having the smallest cross-validation RMSE.

The trained model has been incorporated into a Streamlit app to make predictions easily available via web application.

This project gives hands-on experience in data analysis, machine learning, model evaluation and implementation.
