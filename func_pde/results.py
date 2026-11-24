"""Storage of run parameters, histories, and solution fields."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class RunResult:
    """Final parameters, evaluation arrays, and run metadata."""

    config: dict
    history: dict
    fields: dict
    params_flat: np.ndarray
    model_state: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def save(self, path):
        """Write a compressed NPZ file; return its path."""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        arrays = {"params_flat": np.asarray(self.params_flat)}
        arrays["description"] = np.asarray(
            json.dumps(
                {"format_version": 1, "config": self.config, "metadata": self.metadata},
                default=_json_value,
                sort_keys=True,
            )
        )

        for group in ("history", "fields", "model_state"):
            for name, value in getattr(self, group).items():
                if value is not None:
                    array = np.asarray(value)
                    if array.dtype.hasobject:
                        raise TypeError(f"{group}.{name} must be a numeric/string array")
                    arrays[f"{group}__{name}"] = array

        with path.open("wb") as stream:
            np.savez_compressed(stream, **arrays)

        return path

    @classmethod
    def load(cls, path):
        """Read a RunResult from an NPZ file."""

        with np.load(path, allow_pickle=False) as data:
            description = json.loads(str(data["description"]))
            if description.get("format_version") != 1:
                raise ValueError("Unsupported run format")

            groups = {}
            for group in ("history", "fields", "model_state"):
                prefix = group + "__"
                groups[group] = {
                    k[len(prefix) :]: data[k].copy() for k in data.files if k.startswith(prefix)
                }

            return cls(
                config=description["config"],
                metadata=description.get("metadata", {}),
                params_flat=data["params_flat"].copy(),
                **groups,
            )


def _json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")
