"""
=============================================================
  INTERNSHIP TASK - 1: DATA PIPELINE DEVELOPMENT
  Author  : Kartikay Verma
  Purpose : Automate ETL (Extract, Transform, Load) process
            using Pandas and Scikit-learn
=============================================================
"""

import os
import logging
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
)
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_california_housing   # sample dataset

# ─────────────────────────────────────────────
#  LOGGING SETUP
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
#  STEP 1 — EXTRACT
# ═══════════════════════════════════════════════════════════

def extract(source: str = "sample") -> pd.DataFrame:
    """
    Load data from a CSV file or (by default) the built-in
    California Housing sample dataset.

    Parameters
    ----------
    source : str
        Path to a CSV file  OR  "sample" to use the demo dataset.

    Returns
    -------
    pd.DataFrame  –  raw data
    """
    log.info("── EXTRACT ──────────────────────────────────────")

    if source == "sample":
        log.info("Loading built-in California Housing dataset …")
        housing = fetch_california_housing(as_frame=True)
        df = housing.frame.copy()

        # Inject synthetic issues so the Transform step has work to do
        rng = np.random.default_rng(42)
        # Add a fake categorical column
        df["OceanProximity"] = rng.choice(
            ["NEAR BAY", "INLAND", "<1H OCEAN", "NEAR OCEAN", "ISLAND"],
            size=len(df),
        )
        # Sprinkle NaNs (~5 %)
        for col in df.select_dtypes(include=np.number).columns[:4]:
            idx = rng.choice(df.index, size=int(0.05 * len(df)), replace=False)
            df.loc[idx, col] = np.nan

        log.info(f"Dataset shape  : {df.shape}")
        log.info(f"Columns        : {list(df.columns)}")
    else:
        log.info(f"Reading CSV → {source}")
        df = pd.read_csv(source)
        log.info(f"Dataset shape  : {df.shape}")

    return df


# ═══════════════════════════════════════════════════════════
#  STEP 2 — TRANSFORM
# ═══════════════════════════════════════════════════════════

class DataTransformer:
    """
    Handles all preprocessing / transformation steps:
      • Duplicate removal
      • Missing-value imputation
      • Feature scaling  (numeric)
      • Encoding         (categorical)
      • Train / test split
      • Scikit-learn Pipeline construction
    """

    def __init__(
        self,
        target_col: str,
        num_strategy: str = "median",
        cat_strategy: str = "most_frequent",
        scaler: str = "standard",          # "standard" | "minmax"
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        self.target_col    = target_col
        self.num_strategy  = num_strategy
        self.cat_strategy  = cat_strategy
        self.scaler        = scaler
        self.test_size     = test_size
        self.random_state  = random_state

        # Set after fit()
        self.numeric_cols      = []
        self.categorical_cols  = []
        self.pipeline_         = None
        self.label_encoders_   = {}

    # ── helpers ──────────────────────────────────────────
    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        before = len(df)
        df = df.drop_duplicates()
        removed = before - len(df)
        log.info(f"Duplicates removed : {removed}")
        return df

    def _report_missing(self, df: pd.DataFrame) -> None:
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if missing.empty:
            log.info("No missing values detected.")
        else:
            log.info(f"Missing values:\n{missing.to_string()}")

    def _build_sklearn_pipeline(self) -> ColumnTransformer:
        scaler_obj = (
            StandardScaler() if self.scaler == "standard" else MinMaxScaler()
        )

        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy=self.num_strategy)),
            ("scaler",  scaler_obj),
        ])

        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy=self.cat_strategy,
                                      fill_value="missing")),
            ("onehot",  OneHotEncoder(handle_unknown="ignore",
                                      sparse_output=False)),
        ])

        preprocessor = ColumnTransformer(transformers=[
            ("num", numeric_transformer,  self.numeric_cols),
            ("cat", categorical_transformer, self.categorical_cols),
        ])

        return preprocessor

    # ── main method ──────────────────────────────────────
    def fit_transform(self, df: pd.DataFrame):
        """
        Returns
        -------
        X_train, X_test, y_train, y_test  –  ready for modelling
        feature_names                      –  list[str]
        """
        log.info("── TRANSFORM ────────────────────────────────────")

        # 1. Remove duplicates
        df = self._remove_duplicates(df)

        # 2. Report missing
        self._report_missing(df)

        # 3. Separate target
        if self.target_col not in df.columns:
            raise ValueError(f"Target column '{self.target_col}' not found.")
        y = df[self.target_col]
        X = df.drop(columns=[self.target_col])

        # 4. Identify column types
        self.numeric_cols     = X.select_dtypes(include=np.number).columns.tolist()
        self.categorical_cols = X.select_dtypes(include="object").columns.tolist()
        log.info(f"Numeric cols     : {self.numeric_cols}")
        log.info(f"Categorical cols : {self.categorical_cols}")

        # 5. Train / test split  (split BEFORE fitting to prevent leakage)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
        )
        log.info(f"Train size : {X_train.shape}   Test size : {X_test.shape}")

        # 6. Build & fit sklearn pipeline
        self.pipeline_ = self._build_sklearn_pipeline()
        X_train_processed = self.pipeline_.fit_transform(X_train)
        X_test_processed  = self.pipeline_.transform(X_test)

        # 7. Recover feature names
        ohe_features = (
            self.pipeline_
            .named_transformers_["cat"]["onehot"]
            .get_feature_names_out(self.categorical_cols)
            .tolist()
        ) if self.categorical_cols else []

        feature_names = self.numeric_cols + ohe_features
        log.info(f"Total features after encoding : {len(feature_names)}")

        return X_train_processed, X_test_processed, y_train, y_test, feature_names


# ═══════════════════════════════════════════════════════════
#  STEP 3 — LOAD
# ═══════════════════════════════════════════════════════════

def load(
    X_train, X_test, y_train, y_test,
    feature_names: list[str],
    output_dir: str = "processed_data",
) -> None:
    """
    Save processed arrays as CSV files ready for downstream modelling.

    Parameters
    ----------
    output_dir : str  –  folder where files will be saved.
    """
    log.info("── LOAD ─────────────────────────────────────────")
    os.makedirs(output_dir, exist_ok=True)

    def _save(array, target_series, filename):
        df = pd.DataFrame(array, columns=feature_names)
        df.insert(0, "target", target_series.values)
        path = os.path.join(output_dir, filename)
        df.to_csv(path, index=False)
        log.info(f"Saved → {path}  ({df.shape[0]} rows × {df.shape[1]} cols)")

    _save(X_train, y_train, "train.csv")
    _save(X_test,  y_test,  "test.csv")
    log.info("All files written successfully.")


# ═══════════════════════════════════════════════════════════
#  ORCHESTRATOR  –  run the full pipeline
# ═══════════════════════════════════════════════════════════

def run_pipeline(
    source: str = "sample",
    target_col: str = "MedHouseVal",
    output_dir: str = "processed_data",
    scaler: str = "standard",
    test_size: float = 0.2,
) -> dict:
    """
    Entry point — chains Extract → Transform → Load.

    Returns a summary dict with shapes and output paths.
    """
    log.info("╔══════════════════════════════════════════════╗")
    log.info("║   ETL Pipeline  –  Kartikay Verma            ║")
    log.info("╚══════════════════════════════════════════════╝")

    # ── Extract ────────────────────────────────────────
    raw_df = extract(source)

    # ── Transform ──────────────────────────────────────
    transformer = DataTransformer(
        target_col=target_col,
        scaler=scaler,
        test_size=test_size,
    )
    X_train, X_test, y_train, y_test, feature_names = transformer.fit_transform(raw_df)

    # ── Load ───────────────────────────────────────────
    load(X_train, X_test, y_train, y_test, feature_names, output_dir)

    summary = {
        "train_shape" : X_train.shape,
        "test_shape"  : X_test.shape,
        "features"    : feature_names,
        "output_dir"  : output_dir,
    }

    log.info("Pipeline completed successfully ✓")
    return summary


# ═══════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    # ── Configuration ──────────────────────────────────
    CONFIG = {
        "source"     : "sample",          # Replace with "your_file.csv" if needed
        "target_col" : "MedHouseVal",     # Column to predict
        "output_dir" : "processed_data",
        "scaler"     : "standard",        # "standard" or "minmax"
        "test_size"  : 0.2,
    }

    summary = run_pipeline(**CONFIG)

    print("\n" + "─" * 48)
    print("  PIPELINE SUMMARY")
    print("─" * 48)
    print(f"  Train shape  : {summary['train_shape']}")
    print(f"  Test  shape  : {summary['test_shape']}")
    print(f"  # Features   : {len(summary['features'])}")
    print(f"  Output dir   : {summary['output_dir']}/")
    print("─" * 48)
