import pandas as pd
import numpy as np
from typing import Dict
import yaml


class MetricsCalculator:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.filters = self.config["filters"]
        self.statuses = self.config["statuses"]

    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        status_cols = self._find_status_columns(df)
        df["time_to_market_min"] = self.calculate_time_to_market(df, status_cols)
        df["dev_time_min"]       = self.calculate_dev_time(df, status_cols)
        df["ping_pong_count"]    = self.calculate_ping_pong(df)
        df["reaction_time_min"]  = self.calculate_reaction_time(df, status_cols)
        return df

    def _find_status_columns(self, df: pd.DataFrame) -> Dict[str, str]:
        status_keywords = {
            "сбор данных":        ["status_data_collection_min", "сбор_данных"],
            "открыт":             ["status_open_min", "открыт"],
            "на стороне менеджера": ["status_manager_min", "на_стороне_менеджера"],
            "бэклог разработки":  ["status_backlog_min", "бэклог_разработки"],
            "в работе":           ["status_in_progress_min", "в_работе"],
            "решен":              ["status_resolved_min", "решен"],
            "сопоставление":      ["status_matching_min", "сопоставление"],
        }
        status_mapping = {}
        for status, keywords in status_keywords.items():
            for col in df.columns:
                col_lower = col.lower()
                for keyword in keywords:
                    if keyword.lower() == col_lower or keyword.lower() in col_lower:
                        status_mapping[status] = col
                        break
                if status in status_mapping:
                    break
        return status_mapping

    def calculate_time_to_market(self, df: pd.DataFrame, status_cols: Dict[str, str]) -> pd.Series:
        exclude_statuses = [s.lower() for s in self.filters["exclude_from_ttm"]]
        cols_to_sum = [col for status, col in status_cols.items()
                       if status.lower() not in exclude_statuses]
        for col in df.columns:
            col_lower = col.lower()
            is_excluded = any(excl in col_lower for excl in exclude_statuses)
            is_time_col = any(s.lower() in col_lower for s in self.statuses)
            if is_time_col and not is_excluded and col not in cols_to_sum:
                cols_to_sum.append(col)
        if not cols_to_sum:
            return pd.Series([0] * len(df), index=df.index)
        ttm = pd.Series([0.0] * len(df), index=df.index)
        for col in cols_to_sum:
            if col in df.columns:
                ttm += pd.to_numeric(df[col], errors="coerce").fillna(0)
        return ttm

    def calculate_dev_time(self, df: pd.DataFrame, status_cols: Dict[str, str]) -> pd.Series:
        dev_statuses = [s.lower() for s in self.filters["dev_time_statuses"]]
        dev_time = pd.Series([0.0] * len(df), index=df.index)
        for status, col in status_cols.items():
            if status.lower() in dev_statuses:
                dev_time += pd.to_numeric(df[col], errors="coerce").fillna(0)
        for col in df.columns:
            col_lower = col.lower()
            for dev_status in dev_statuses:
                if dev_status in col_lower and col not in status_cols.values():
                    dev_time += pd.to_numeric(df[col], errors="coerce").fillna(0)
                    break
        return dev_time

    def calculate_ping_pong(self, df: pd.DataFrame) -> pd.Series:
        ping_pong_keywords = ["ping", "pong", "переброс", "переход", "transfer", "reassign"]
        ping_pong_col = None
        for col in df.columns:
            col_lower = col.lower()
            for keyword in ping_pong_keywords:
                if keyword in col_lower:
                    ping_pong_col = col
                    break
            if ping_pong_col:
                break
        if ping_pong_col:
            return pd.to_numeric(df[ping_pong_col], errors="coerce").fillna(1).astype(int)
        return pd.Series([1] * len(df), index=df.index)

    def calculate_reaction_time(self, df: pd.DataFrame, status_cols: Dict[str, str]) -> pd.Series:
        pre_dev_statuses = ["сбор данных", "открыт", "на стороне менеджера"]
        reaction_time = pd.Series([0.0] * len(df), index=df.index)
        for status, col in status_cols.items():
            if status.lower() in pre_dev_statuses:
                reaction_time += pd.to_numeric(df[col], errors="coerce").fillna(0)
        return reaction_time

    def get_summary_stats(self, df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        metrics = ["time_to_market_min", "dev_time_min", "ping_pong_count", "reaction_time_min"]
        stats = {}
        for metric in metrics:
            if metric in df.columns:
                stats[metric] = {
                    "mean":   df[metric].mean(),
                    "median": df[metric].median(),
                    "std":    df[metric].std(),
                    "min":    df[metric].min(),
                    "max":    df[metric].max(),
                    "q25":    df[metric].quantile(0.25),
                    "q75":    df[metric].quantile(0.75),
                }
        return stats

    def get_stats_by_team(self, df: pd.DataFrame) -> pd.DataFrame:
        group_col = "team_type" if "team_type" in df.columns else "component"
        if group_col not in df.columns:
            return pd.DataFrame()
        metrics = ["time_to_market_min", "dev_time_min", "ping_pong_count"]
        available_metrics = [m for m in metrics if m in df.columns]
        if not available_metrics:
            return pd.DataFrame()
        return df.groupby(group_col)[available_metrics].agg(["mean", "median", "count"])
