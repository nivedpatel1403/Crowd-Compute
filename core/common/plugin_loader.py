from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Dict, Type

from core.common.schema import BasePlugin


def discover_plugins(package_name: str = "core.plugins") -> Dict[str, Type[BasePlugin]]:
    """
    Auto-discover all concrete BasePlugin subclasses under the given package.
    """
    registry: Dict[str, Type[BasePlugin]] = {}
    package = importlib.import_module(package_name)
    package_path = getattr(package, "__path__", None)
    if not package_path:
        return registry

    for _, module_name, _ in sorted(
        pkgutil.iter_modules(package_path, prefix=f"{package_name}.")
    ):
        module = importlib.import_module(module_name)
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(obj, BasePlugin)
                and obj is not BasePlugin
                and not inspect.isabstract(obj)
            ):
                job_type = obj.get_job_type()
                if job_type in registry and registry[job_type] is not obj:
                    raise ValueError(
                        f"Duplicate plugin job_type '{job_type}': "
                        f"{registry[job_type].__name__} and {obj.__name__}"
                    )
                registry[job_type] = obj

    return registry
