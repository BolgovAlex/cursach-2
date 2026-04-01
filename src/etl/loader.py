import pandas as pd
from pathlib import Path
from typing import Dict, Optional, Tuple
import yaml


class ExcelLoader:
    COLUMN_MAPPING = {
        "ключ": "ticket_id",
        "компонент": "component",
        "тип": "issue_type",
        "статус": "status",
        "резолюция": "resolution",
        "дата_создания": "created_at",
        "дата_обновления": "updated_at",
        "исполнитель": "assignee",
        "dutygpt_prediction_result": "dutygpt_prediction",
        "обращения_на_дюти": "duty_requests",
        "количество_обращений": "request_count",
        "пинг_понг_обращения": "ping_pong_count",
        "пинг_понг_обращений": "ping_pong_count",
        "наличие_заказчиков": "has_customers",
        "issue_key": "ticket_id",
        "сбор_данных": "status_data_collection_min",
        "открыт": "status_open_min",
        "сопоставление": "status_matching_min",
        "на_стороне_менеджера": "status_manager_min",
        "бэклог_разработки": "status_backlog_min",
        "в_работе": "status_in_progress_min",
        "решен": "status_resolved_min",
    }

    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        self.raw_dir = Path(self.config["data"]["raw_dir"])
        self.components_map = self.config["components"]

    def _load_config(self, config_path: str) -> dict:
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def load_tasks(self, file_path: Optional[str] = None) -> pd.DataFrame:
        if file_path is None:
            file_path = self.raw_dir / self.config["data"]["tasks_file"]
        df = pd.read_excel(file_path)
        df = self._normalize_columns(df)
        if "component" in df.columns:
            df["team_type"] = df["component"].map(self.components_map)
        return df

    def load_time_to_market(self, file_path: Optional[str] = None) -> pd.DataFrame:
        if file_path is None:
            file_path = self.raw_dir / self.config["data"]["time_to_market_file"]
        df = pd.read_excel(file_path)
        df = self._normalize_columns(df)
        return df

    def load_all(self,
                 tasks_path: Optional[str] = None,
                 ttm_path: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        return self.load_tasks(tasks_path), self.load_time_to_market(ttm_path)

    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        df.columns = (
            df.columns
            .str.lower()
            .str.strip()
            .str.replace(" ", "_")
            .str.replace("-", "_")
        )
        return df.rename(columns=self.COLUMN_MAPPING)

    def get_column_info(self, df: pd.DataFrame) -> Dict[str, str]:
        return {col: str(df[col].dtype) for col in df.columns}
