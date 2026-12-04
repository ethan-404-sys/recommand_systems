"""Canonical dataset metadata, independent of loaders and artifacts."""

from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    display_name: str
    role: str
    category_source: str
    user_id_kind: str
    has_prices: bool
    has_cart_order: bool
    default_pool_tag: str
    frozen_test_users: int | None = None
    supports_bct: bool = True


# Registry order is the historical loader/CLI order, not the frozen report order.
DATASET_REGISTRY = MappingProxyType({spec.name: spec for spec in (
    DatasetSpec("instacart", "Instacart", "main", "aisle_id", "str", False, True, "main_N200", 108_963),
    DatasetSpec("complete_journey", "Complete Journey", "appendix", "COMMODITY_DESC", "str",
                True, False, "main_N200", 1_590),
    DatasetSpec("online_retail_ii", "Online Retail II", "appendix", "text_pseudo_category", "str",
                True, False, "main_N200", 2_770),
    DatasetSpec("hm_fashion", "H&M Fashion", "main", "product_type_no", "int64",
                True, False, "nobct_N200", supports_bct=False),
)})
FROZEN_THREE_DATASETS = ("instacart", "online_retail_ii", "complete_journey")


def get_dataset_spec(name: str) -> DatasetSpec:
    return DATASET_REGISTRY[name]


def list_datasets(*, role: str | None = None, frozen_only: bool = False,
                  supports_bct: bool | None = None) -> tuple[str, ...]:
    """List names in loader order, or frozen report order for the frozen panel."""
    names = FROZEN_THREE_DATASETS if frozen_only else DATASET_REGISTRY
    return tuple(name for name in names
                 if (role is None or DATASET_REGISTRY[name].role == role)
                 and (supports_bct is None or DATASET_REGISTRY[name].supports_bct == supports_bct))
