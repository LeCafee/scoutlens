import pandas as pd
import numpy as np

def filter_players(df:pd.DataFrame):
    df = df[df['Pos']!='GK'] 
    df = df[df["MP"] >= 20]

    return df

def handle_missing(df:pd.DataFrame):
    df = df.replace([np.inf, -np.inf], np.nan)
    return df.fillna(0)


def clean_data(df:pd.DataFrame):
    df = filter_players(df)
    df = handle_missing(df)
    return df