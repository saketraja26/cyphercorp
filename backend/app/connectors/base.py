from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd


class BaseConnector(ABC):
    """Abstract interface for external database & SaaS live data connectors."""

    def __init__(self, connection_config: Dict[str, Any]):
        self.config = connection_config

    @abstractmethod
    def test_connection(self) -> bool:
        """Verify credentials and network reachability."""
        pass

    @abstractmethod
    def fetch_schema(self) -> List[Dict[str, Any]]:
        """Inspect external database tables and column dtypes."""
        pass

    @abstractmethod
    def fetch_data(
        self,
        table_name: str,
        incremental_cursor: Optional[Any] = None,
        limit: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, Any]:
        """
        Fetch dataset records from external source.
        Returns (DataFrame, next_incremental_cursor).
        """
        pass
