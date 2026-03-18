# scripts/preprocess_ashrae.py
from __future__ import annotations
import sys
import argparse
from pathlib import Path
import yaml
from typing import Dict, Any

# ensure src on path
project_root = Path(__file__).resolve().parents[1]
sys.path.append(str(project_root / "src"))

from preprocess.ashrae_preprocessor import ASHRAEPreprocessor, CleanConfig
from logging_utils import get_logger


def _load_config(config_path: Path) -> Dict[str, Any]:
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    # sensible defaults (same fields as your original)
    return {
        "data_paths": {
            "raw_ashrae_root": "data/raw/ashrae_gepiii",
            "output_root": "data/processed/ashrae_clean",
        },
        "logging": {"level": "INFO"},
        "cleaning": {
            "air_temp_min": -30.0,
            "air_temp_max": 55.0,
            "dew_temp_min": -40.0,
            "dew_temp_max": 35.0,
            "max_interpolate_hours": 3,
            "min_nonzero_fraction": 0.10,
            "max_zeros_consec_hours": 24,
            "outlier_iqr_factor": 3.0,
            "outlier_cap_percentile": 99,
            "min_duration_days": 365,
            "min_square_meters": 100.0,
            "min_duration_days_for_milp": 90,
            "max_missing_frac_for_milp": 0.05,
            "max_zeros_frac_for_milp": 0.30,
            "min_weather_coverage_for_milp": 0.95,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser("ASHRAE GEPIII preprocessing")
    ap.add_argument("--config", type=str, default="configs/preprocess_config.yaml")
    ap.add_argument("--raw-data", type=str, help="Override raw ASHRAE root")
    ap.add_argument("--output", type=str, help="Override output root")
    args = ap.parse_args()

    cfg_path = project_root / args.config
    cfg = _load_config(cfg_path)

    if args.raw_data:
        cfg["data_paths"]["raw_ashrae_root"] = args.raw_data
    if args.output:
        cfg["data_paths"]["output_root"] = args.output

    raw_root = project_root / cfg["data_paths"]["raw_ashrae_root"]
    out_root = project_root / cfg["data_paths"]["output_root"]

    logger = get_logger("preprocess")
    logger.info("=" * 70)
    logger.info("ASHRAE GEPIII Preprocessing Pipeline")
    logger.info("=" * 70)
    logger.info(f"Project root: {project_root}")
    logger.info(f"Raw data:     {raw_root}")
    logger.info(f"Output:       {out_root}")
    logger.info(f"Config:       {cfg_path}")

    required = ["building_metadata.csv", "weather_train.csv", "weather_test.csv", "train.csv"]
    missing = [f for f in required if not (raw_root / f).exists()]
    if missing:
        logger.error(f"Missing required files under: {raw_root}")
        for f in missing:
            logger.error(f"  - {f}")
        sys.exit(1)


    # ---------------------------------------------------------------------
    # Merge nested config sections into CleanConfig kwargs
    # ---------------------------------------------------------------------
    clean_kwargs = dict(cfg.get("cleaning", {}) or {})

    est = cfg.get("estimation", {}) or {}

    # rc_parameters -> CleanConfig
    rc_est = (est.get("rc_parameters", {}) or {})
    if "validation_enabled" in rc_est:
        clean_kwargs.setdefault("rc_validation_enabled", rc_est["validation_enabled"])
    if "tau_air_range" in rc_est:
        clean_kwargs.setdefault("tau_air_range", tuple(rc_est["tau_air_range"]))
    if "tau_mass_range" in rc_est:
        clean_kwargs.setdefault("tau_mass_range", tuple(rc_est["tau_mass_range"]))

    # hvac_capacity -> CleanConfig
    hvac_est = (est.get("hvac_capacity", {}) or {})
    if "correlation_threshold" in hvac_est:
        clean_kwargs.setdefault("hvac_correlation_threshold", hvac_est["correlation_threshold"])
    if "safety_margin_pct" in hvac_est:
        clean_kwargs.setdefault("hvac_safety_margin_pct", hvac_est["safety_margin_pct"])

    # confidence -> CleanConfig
    conf = cfg.get("confidence", {}) or {}
    if "min_confidence_for_milp" in conf:
        clean_kwargs.setdefault("confidence_min_for_milp", conf["min_confidence_for_milp"])

    # hvac_calibration (new) -> CleanConfig
    hvac_cal = (est.get("hvac_calibration", {}) or {})
    mapping = {
        "enabled": "hvac_calibration_enabled",
        "solar_peak_wm2": "hvac_calibration_solar_peak_wm2",
        "occupancy_gain_w_per_person": "hvac_calibration_occupancy_gain_w_per_person",
        "equipment_gain_w_per_m2": "hvac_calibration_equipment_gain_w_per_m2",
        "lighting_gain_w_per_m2": "hvac_calibration_lighting_gain_w_per_m2",
        "safety_factor": "hvac_calibration_safety_factor",
        "max_w_per_m2": "hvac_calibration_max_w_per_m2",
        "extreme_strategy": "hvac_calibration_extreme_strategy",
    }
    for k, v in mapping.items():
        if k in hvac_cal:
            clean_kwargs.setdefault(v, hvac_cal[k])


    clean_cfg = CleanConfig(**clean_kwargs)

    # Wire through operational settings
    resume = cfg.get("operational", {}).get("resume", False)
    pre = ASHRAEPreprocessor(raw_data_root=raw_root, output_root=out_root, config=clean_cfg, logger=logger, resume=resume)

    try:
        summary = pre.run_full_pipeline()
        logger.info("Preprocessing done.")
        logger.info(f"Approved list: {out_root / 'approved' / 'approved_buildings.csv'}")
        logger.info(f"Report:        {out_root / 'approved' / 'preprocessing_report.yaml'}")
    except Exception as e:
        logger.exception("Preprocessing failed")
        sys.exit(2)


if __name__ == "__main__":
    main()
