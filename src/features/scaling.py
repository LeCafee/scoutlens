"""Feature standardization helpers."""

from sklearn.preprocessing import StandardScaler


def fit_scaler(dataframe):
    if dataframe.empty:
        raise ValueError("Cannot fit a scaler on an empty feature matrix.")
    scaler = StandardScaler()
    scaler.set_output(transform="pandas")
    transformed = scaler.fit_transform(dataframe)
    return transformed, scaler


def transform_data(dataframe, scaler):
    return scaler.transform(dataframe)
