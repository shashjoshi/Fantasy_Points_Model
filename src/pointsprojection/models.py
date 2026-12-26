import pandas as pd
import numpy as np
import xgboost as xgb


#Positions turned into 0/1 columns, fixed so every fold gets the same columns
POSITIONS = ['QB', 'RB', 'WR', 'TE']

def buildxgboost(training_rows, val_rows, feat_cols, tar_col):
    #Hold out the last 4 weeks of the most recent training season for early stopping
    #(never the validation season: that would tune on the rows being scored)
    last = training_rows['season'].max()
    last_week = training_rows.loc[training_rows['season'] == last, 'week'].max()
    stop_mask = (training_rows['season'] == last) & (training_rows['week'] >= last_week - 3)
    fit_rows = training_rows[~stop_mask]
    stop_rows = training_rows[stop_mask]

    #Model inputs: registered features as numbers (bools -> 0/1, nullable ints -> float, NaN kept)
    #plus position as 0/1 columns built from the 'position' column
    def X(df):
        x = df[feat_cols].astype(float)
        for pos in POSITIONS:
            x['is_' + pos] = (df['position'] == pos).astype(float)
        return x

    #Initialize Regressor
    model = xgb.XGBRegressor(
        n_estimators = 1000,
        learning_rate = 0.01,
        max_depth = 5,
        objective = 'reg:squarederror',
        early_stopping_rounds = 30,
        random_state = 42,
    )
    #Train on the fit rows, watching error on the held-out weeks
    model.fit(
        X(fit_rows), fit_rows[tar_col],
        eval_set = [(X(stop_rows), stop_rows[tar_col])],
        verbose = False,
    )
    #Predict the validation season (uses the best round found by early stopping)
    return model.predict(X(val_rows))
    
def buildridgeregression(training_rows, val_rows, feat_cols, tar_col):
    pass

def buildneuralnet(training_rows, val_rows, feat_cols, tar_col): 
    pass

def buildbaseline(training_rows, val_rows, feat_cols, tar_col, col = 'ppr_ewm'):
    #No machine learning. Just uses a players recent average to predict
    #No features used here
    pred = val_rows[col].astype(float)
    #Fill NaN by position mean for NaNs
    no_history = training_rows[trainingrows[col].isna()]
    pos_means = no_hist.groupby('position')[tar_col].mean()
    preds = preds.fillna(val_rows['position'].map(pos_means))
    return preds.to_numpy()
    