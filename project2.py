import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import (
    scale, MinMaxScaler, MaxAbsScaler,
    robust_scale, RobustScaler,
    QuantileTransformer, PowerTransformer,
    normalize, KBinsDiscretizer, Binarizer,
    FunctionTransformer, OneHotEncoder
)
from sklearn.experimental import enable_iterative_imputer  # noqa: must be before IterativeImputer
from sklearn.impute import SimpleImputer, IterativeImputer

df = pd.read_csv("healthcare-dataset-stroke-data.csv")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())