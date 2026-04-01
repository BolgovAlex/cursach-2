import pandas as pd
import numpy as np
from typing import List
import yaml


class DataTransformer:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.filters = self.config["filters"]
        self.thresholds = self.config["thresholds"]
        self.components_map = self.config["components"]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = self.normalize_text_columns(df)
        df = self.filter_by_resolution(df)
        df = self.filter_by_open_time(df)
        df = self.handle_priority(df)
        df = self.add_team_type(df)
        df = self.apply_thresholds(df)
        return df

    def normalize_text_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        text_columns = df.select_dtypes(include=["object"]).columns
        for col in text_columns:
            df[col] = df[col].astype(str).str.lower().str.strip()
            df[col] = df[col].replace("nan", np.nan)
        return df

    def filter_by_resolution(self, df: pd.DataFrame) -> pd.DataFrame:
        valid_resolutions = [r.lower() for r in self.filters["valid_resolutions"]]
        if "resolution" in df.columns:
            mask = df["resolution"].str.lower().isin(valid_resolutions)
            df = df[mask].copy()
            print(f"После фильтрации по резолюции: {len(df)} записей")
        return df

    def filter_by_open_time(self, df: pd.DataFrame) -> pd.DataFrame:
        min_time = self.filters["min_open_time"]
        open_col = None
        for candidate in ["status_open_min", "открыт", "open"]:
            if candidate in df.columns:
                open_col = candidate
                break
            for col in df.columns:
                if candidate in col.lower():
                    open_col = col
                    break
            if open_col:
                break
        if open_col and open_col in df.columns:
            df[open_col] = pd.to_numeric(df[open_col], errors="coerce")
            mask = (df[open_col] >= min_time) | (df[open_col].isna())
            df = df[mask].copy()
            print(f"После фильтрации по времени 'Открыт' >= {min_time} мин: {len(df)} записей")
        return df

    def handle_priority(self, df: pd.DataFrame) -> pd.DataFrame:
        priority_cols = [col for col in df.columns
                         if "приоритет" in col.lower() or "priority" in col.lower()]
        for col in priority_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df.loc[df[col] == 0, col] = np.nan
        return df

    def add_team_type(self, df: pd.DataFrame) -> pd.DataFrame:
        component_col = None
        for col in df.columns:
            if "component" in col.lower() or "компонент" in col.lower():
                component_col = col
                break
        if component_col:
            df["team_type"] = df[component_col].map(
                {k.lower(): v for k, v in self.components_map.items()}
            )
        return df

    def apply_thresholds(self, df: pd.DataFrame) -> pd.DataFrame:
        if "component" in df.columns:
            component_counts = df["component"].value_counts()

            def check_threshold(row):
                comp = row.get("component", "")
                count = component_counts.get(comp, 0)
                threshold = self.thresholds.get(comp, self.thresholds["default"])
                return count >= threshold

            df["meets_threshold"] = df.apply(check_threshold, axis=1)
        else:
            df["meets_threshold"] = True
        return df

    def get_status_columns(self, df: pd.DataFrame) -> List[str]:
        status_keywords = self.config["statuses"]
        status_cols = []
        for col in df.columns:
            col_lower = col.lower()
            for status in status_keywords:
                if status.lower() in col_lower:
                    status_cols.append(col)
                    break
        return status_cols

    def convert_time_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in self.get_status_columns(df):
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        return df
