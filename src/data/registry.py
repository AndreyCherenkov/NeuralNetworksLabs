from collections.abc import Callable

DATASET_REGISTRY: dict[str, Callable] = {}


def register_dataset(name: str, factory: Callable) -> None:
    if name in DATASET_REGISTRY:
        raise ValueError(f"Dataset {name} already registered")
    DATASET_REGISTRY[name] = factory


def get_dataset_factory(name: str) -> Callable:
    return DATASET_REGISTRY[name]
