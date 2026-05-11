import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib


class SinCosTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, columns: list):
        self.columns = columns
        self._col_names = []

    def __create_names(self):
        for col in self.columns:
            self._col_names.append(f"{col}_sin")
            self._col_names.append(f"{col}_cos")

    def fit(self, X, y=None):
        self._col_names.clear()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        self._col_names.clear()
        self.__create_names();
        for col in self.columns:
            values = X[col].values.astype(np.float64)
            rad = np.deg2rad(values)
            X[f"{col}_sin"] = np.sin(rad)
            X[f"{col}_cos"] = np.cos(rad)
            X.drop(columns=[col], inplace=True)
        return X

    @property
    def col_names(self):
        return self._col_names


class TrajectoryPreprocessor:
    def __init__(self, angle_columns: list, scale_columns: list):
        self.angle_columns = angle_columns
        self.scale_columns = scale_columns

        self.sin_cos_transformer = SinCosTransformer(columns=angle_columns)

        sin_cos_step = ("sin_cos", self.sin_cos_transformer)

        scaler_step = (
            "scaler",
            ColumnTransformer(
                transformers=[
                    ("num_scaler", MinMaxScaler(feature_range=(-1, 1)), scale_columns)
                ],
                remainder="passthrough",
                verbose_feature_names_out=False
            ),
        )

        self.pipeline = Pipeline(steps=[sin_cos_step, scaler_step])

    def fit(self, df: pd.DataFrame):
        self.pipeline.fit(df)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        result = self.pipeline.transform(df)
        col = df.columns
        filtered_col = [word for word in col if word not in (self.angle_columns + self.scale_columns)]
        finish_cols = np.array(self.scale_columns + filtered_col + self.sin_cos_transformer.col_names)
        return pd.DataFrame(result, columns=finish_cols)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform(df)

    def save(self, path: str):
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "TrajectoryPreprocessor":
        return joblib.load(path)