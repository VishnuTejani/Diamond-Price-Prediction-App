# Diamond price prediction

How much of a diamond’s price can a model explain using its measurements and grades? This Streamlit app lets you explore the included [diamond dataset](diamonds.csv), train a regression model and evaluate its predictions on held-out rows.

## Try a comparison

1. Open **EDA**, select **Bivariate** and choose `carat` to explore weight and price.
2. Set **Select Test Size** to 0.20 to hold out 20% of the rows.
3. Choose **Linear Regression** and check **Show Result**. Record the mean squared error (MSE) and R².
4. Switch to **Random Forest Regressor** and keep the same test size. Compare both scores. The fixed split seed keeps the test rows consistent.
5. Use **Download Models** to save the fitted model and preprocessing objects.

For the same test rows, lower MSE and higher R² indicate a closer fit. MSE gives large prediction errors more weight. Repeated comparisons on one test set can make a final performance estimate optimistic.

## How it works

The app separates `price` from the input columns before splitting the data. It standardizes numerical features and applies ordinal encoding to `cut`, `color` and `clarity`. Both transformations are fitted on the training rows.

| Model family | Options |
| --- | --- |
| Linear and polynomial | Linear regression, Ridge, Lasso, polynomial regression |
| Trees and ensembles | Decision tree, random forest, gradient boosting, AdaBoost |
| Other regressors | Support vector regression, k-nearest neighbors |

## Run locally

Use a Python virtual environment and run these commands from the repository root so the app can find `diamonds.csv`.

```bash
python -m pip install -r requirements.txt
python -m streamlit run DiamondPricePrediction_.py
```

[View the Streamlit source](DiamondPricePrediction_.py)
