import pandas as pd
from pathlib import Path
from typing import Optional
import yaml

from .loader import ExcelLoader
from .transform import DataTransformer
from .metrics import MetricsCalculator


class ETLPipeline:
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.loader = ExcelLoader(config_path)
        self.transformer = DataTransformer(config_path)
        self.calculator = MetricsCalculator(config_path)
        self.processed_dir = Path(self.config["data"]["processed_dir"])
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def run(self,
            tasks_path: Optional[str] = None,
            ttm_path: Optional[str] = None,
            save: bool = True) -> pd.DataFrame:
        print("=" * 50)
        print("ETL Pipeline Started")
        print("=" * 50)

        print("\n[1/4] Загрузка данных...")
        tasks_df = self.loader.load_tasks(tasks_path)
        print(f"  Загружено задач: {len(tasks_df)}")

        try:
            ttm_df = self.loader.load_time_to_market(ttm_path)
            print(f"  Загружено TTM записей: {len(ttm_df)}")
            if "ticket_id" in tasks_df.columns and "ticket_id" in ttm_df.columns:
                tasks_df = tasks_df.merge(ttm_df, on="ticket_id", how="left")
                print(f"  После объединения: {len(tasks_df)} записей")
        except Exception as e:
            print(f"  TTM файл не загружен: {e}")

        print("\n[2/4] Трансформация данных...")
        transformed_df = self.transformer.transform(tasks_df)
        transformed_df = self.transformer.convert_time_columns(transformed_df)
        print(f"  После трансформации: {len(transformed_df)} записей")

        print("\n[3/4] Расчёт метрик...")
        result_df = self.calculator.calculate_all(transformed_df)

        stats = self.calculator.get_summary_stats(result_df)
        print("\n  Сводная статистика:")
        for metric, values in stats.items():
            print(f"    {metric}: mean={values.get('mean', 0):.1f}, median={values.get('median', 0):.1f}")

        if save:
            print("\n[4/4] Сохранение результатов...")
            output_path = self.processed_dir / "processed_tasks.csv"
            result_df.to_csv(output_path, index=False, encoding="utf-8-sig")
            parquet_path = self.processed_dir / "processed_tasks.parquet"
            result_df.to_parquet(parquet_path, index=False)
            print(f"  Сохранено: {output_path}, {parquet_path}")

        print("\n" + "=" * 50)
        print("ETL Pipeline Completed")
        print("=" * 50)
        return result_df

    def run_quick(self, file_path: str) -> pd.DataFrame:
        df = self.loader.load_tasks(file_path)
        df = self.transformer.transform(df)
        df = self.transformer.convert_time_columns(df)
        df = self.calculator.calculate_all(df)
        return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="ETL Pipeline")
    parser.add_argument("--tasks", "-t", default=None)
    parser.add_argument("--ttm", default=None)
    parser.add_argument("--config", "-c", default="config.yaml")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    pipeline = ETLPipeline(config_path=args.config)
    result = pipeline.run(
        tasks_path=args.tasks or "tasks_with_fields.xlsx",
        ttm_path=args.ttm or "Time_to_market_min.xlsx",
        save=not args.no_save,
    )
    print(f"\nИтоговый DataFrame: {result.shape}")
