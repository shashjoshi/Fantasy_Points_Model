import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


#Positions turned into 0/1 columns, fixed so every fold gets the same columns
POSITIONS = ['QB', 'RB', 'WR', 'TE']

def _design(df, feat_cols):
    #Model inputs: registered features as numbers {bools:0/1, nullable ints:float, NaN:kept}
    #Positions as 0/1 columns built from position column
    x = df[feat_cols].astype(float)
    for pos in POSITIONS:
        x['is_' + pos] = (df['position'] == pos).astype(float)
    return x

def _holdoutsplit(training_rows):
    #Hold out last 4 weeks of the most recent training season for tuning
    last = training_rows['season'].max()
    last_week = training_rows.loc[training_rows['season'] == last, 'week'].max()
    mask = (training_rows['season'] == last) & (training_rows['week'] >= last_week - 3)
    return training_rows[~mask], training_rows[mask]

    
def buildxgboost(training_rows, val_rows, feat_cols, tar_col):
    fit_rows, stop_rows = _holdoutsplit(training_rows)

    #Initialize Regressor
    model = xgb.XGBRegressor(
        n_estimators = 1000,
        learning_rate = 0.01,
        max_depth = 5,
        objective = 'reg:squarederror',
        early_stopping_rounds = 30,
        random_state = 42,
    )

    #Train on fit rows, watch error on hold outs
    model.fit(
        _design(fit_rows, feat_cols), fit_rows[tar_col],
        eval_set = [(_design(stop_rows, feat_cols), stop_rows[tar_col])]
        verbose = False,
    )

    #Predict the validation season
    return model.predict(_design(val_rows, feat_cols))

#Alpha [Candidates] grid for Ridge Regression, log scale 0.01 to 10,000
RIDGE_ALPHAS = [0.01, 0.1, 1, 10, 100, 1000, 10000]
def buildridgeregression(training_rows, val_rows, feat_cols, tar_col):
    #One pooled model for consistency
    #Position shifts intercept, and affects the models prediction
    def pipe(alpha):
         #Median fill plus 0/1 column for each feature to track missing
        return make_pipeline(
            SimpleImputer(strategy = 'median', add_indicator = True),
            StandardScaler(),
            Ridge(alpha = alpha),
        )

    #Tune alpha on same held-out weeks
    #Score by squared error like XGBoost's early stopping
    fit_rows, hold_rows = _holdoutsplit(training_rows)
    x_fit, y_fit = _design(fit_rows, feat_cols), fit_rows[tar_col]
    x_hold, y_hold = _design(hold_rows, feat_cols), hold_rows[tar_col]
    hold_mse = {}
    for a in RIDGE_ALPHAS:
        preds = pipe(a).fit(x_fit, y_fit).predict(x_hold)
        hold_mse[alpha] = np.mean((y_hold - preds)**2)
    best_alpha = min(hold_mse, key = hold_mse.get)

    #Refit on optimal alpha
    model = pipe(best_alpha).fit(_design(training_rows, feat_cols), training_rows[tar_col])
    #No negative clipping
    return model.predict(_design(val_rows, feat_cols))

def buildneuralnet(training_rows, val_rows, feat_cols, tar_col): 
    pass

def buildbaseline(training_rows, val_rows, feat_cols, tar_col, col = 'ppr_ewm'):
    #No machine learning. Just uses a players recent average to predict
    #No features used here
    preds = val_rows[col].astype(float)
    #Fill NaN by position mean for NaNs
    no_history = training_rows[trainingrows[col].isna()]
    pos_means = no_hist.groupby('position')[tar_col].mean()
    preds = preds.fillna(val_rows['position'].map(pos_means))
    return preds.to_numpy()
    