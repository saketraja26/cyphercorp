import os
import sys
import tempfile
import unittest
from pathlib import Path
import pandas as pd

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.datasets.query_engine import (
    execute_sql_duckdb,
    get_dataset_schema_duckdb,
    profile_dataset_duckdb,
    load_dataset_dataframe,
)
from app.datasets.storage import (
    ObjectStorageClient,
    get_dataset_parquet_path,
    ensure_dataset_file,
)
from app.models.dataset import Dataset
from app.profiling.profiler import profile_csv
from app.sql.sql_engine import execute_sql_query, get_dataset_schema


class TestPhase1QueryEngine(unittest.TestCase):
    def setUp(self):
        # Create a synthetic dataset
        self.df = pd.DataFrame({
            "id": range(1, 1001),
            "category": ["Alpha", "Beta", "Gamma", "Delta"] * 250,
            "revenue": [10.5 * i for i in range(1, 1001)],
            "quantity": [i % 50 for i in range(1, 1001)],
        })
        
        self.temp_dir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.temp_dir.name) / "synthetic_data.csv"
        self.parquet_path = Path(self.temp_dir.name) / "synthetic_data.parquet"
        
        self.df.to_csv(self.csv_path, index=False)
        self.df.to_parquet(self.parquet_path, index=False)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_duckdb_schema_and_query_execution(self):
        schema = get_dataset_schema_duckdb(str(self.parquet_path))
        self.assertEqual(schema["total_rows"], 1000)
        self.assertEqual(schema["column_count"], 4)
        
        # Test SQL query execution via DuckDB
        res = execute_sql_duckdb(str(self.parquet_path), "SELECT category, SUM(revenue) as total_rev FROM dataset GROUP BY category")
        self.assertEqual(res["row_count"], 4)
        self.assertTrue(res["is_aggregate"])
        self.assertEqual(res["total_dataset_rows"], 1000)

    def test_duckdb_profiling(self):
        profile = profile_dataset_duckdb(str(self.parquet_path))
        self.assertEqual(profile["row_count"], 1000)
        self.assertEqual(profile["column_count"], 4)
        self.assertIn("revenue", profile["numeric_statistics"])
        self.assertEqual(profile["numeric_statistics"]["revenue"]["min"], 10.5)

    def test_duckdb_dataframe_loader(self):
        df_loaded = load_dataset_dataframe(str(self.parquet_path), columns=["category", "revenue"], limit=10)
        self.assertEqual(len(df_loaded), 10)
        self.assertListEqual(list(df_loaded.columns), ["category", "revenue"])

    def test_profiler_and_sql_engine_wrappers(self):
        profile = profile_csv(str(self.parquet_path))
        self.assertEqual(profile["row_count"], 1000)

        schema = get_dataset_schema(str(self.parquet_path))
        self.assertEqual(schema["total_rows"], 1000)

        query_res = execute_sql_query(str(self.parquet_path), "SELECT * FROM dataset LIMIT 5")
        self.assertEqual(query_res["row_count"], 5)

    def test_storage_fallback_and_parquet_generation(self):
        dataset = Dataset(
            id=999,
            name="synthetic_data",
            file_path=str(self.csv_path),
            user_id=101,
            row_count=1000,
            column_count=4,
        )
        
        p_path = get_dataset_parquet_path(dataset)
        self.assertTrue(p_path.is_file())
        self.assertEqual(p_path.suffix, ".parquet")

        c_path = ensure_dataset_file(dataset)
        self.assertTrue(c_path.is_file())


if __name__ == "__main__":
    unittest.main()
