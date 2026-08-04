from sklearn.preprocessing import StandardScaler

def fit_scaler(df):
    scaler = StandardScaler()
    scaler.set_output(transform="pandas")
    X_scaled = scaler.fit_transform(df)
    return X_scaled, scaler


def transform_data(df, scaler):
    return scaler.transform(df)