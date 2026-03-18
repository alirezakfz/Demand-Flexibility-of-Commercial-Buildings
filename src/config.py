from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict
import yaml

@dataclass
class Cfg:
    base: Dict[str, Any]
    dataset: Dict[str, Any] | None = None
    sampler: Dict[str, Any] | None = None
    clustering: Dict[str, Any] | None = None

    def get(self, *keys, default=None):
        cur = {**(self.base or {})}
        for k in keys:
            cur = cur.get(k, {})
        return cur if cur != {} else default

def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def resolve_paths(cfg: Dict[str, Any]) -> Dict[str, Any]:
    # ensures output dirs exist; expanduser + resolve
    paths = cfg.get("paths", {})
    for k, v in paths.items():
        if isinstance(v, str) and (k.endswith("_root") or k.endswith("_dir")):
            p = Path(v).expanduser().resolve()
            p.mkdir(parents=True, exist_ok=True)
            paths[k] = str(p)
    cfg["paths"] = paths
    return cfg

def load_configs(base, dataset=None, sampler=None, clustering=None) -> Cfg:
    base_cfg = resolve_paths(load_yaml(base))
    ds_cfg = load_yaml(dataset) if dataset else None
    sm_cfg = load_yaml(sampler) if sampler else None
    cl_cfg = load_yaml(clustering) if clustering else None
    return Cfg(base=base_cfg, dataset=ds_cfg, sampler=sm_cfg, clustering=cl_cfg)
