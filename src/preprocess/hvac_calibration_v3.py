"""
src/preprocess/hvac_calibration_v3.py

Corrected HVAC capacity calibration for MILP feasibility.

This replaces the _calibrate_hvac_capacity method in ashrae_preprocessor.py.

Changes from v2:
  1. ENVELOPE HEAT TRANSFER now included in the heat balance
     (the biggest omission in v2 -- caused E0 comfort violations)
  2. Solar peak matched to EXPERIMENT conditions (800 W/mÂ², not 600)
  3. All THREE weather conditions are checked (hot, cold, mild)
     and the worst-case drives the calibration
  4. Per-condition headroom ratio stored in template for analysis
  5. Cold-winter HEATING load is now properly accounted for
     (the building needs to heat against envelope losses)

The heat balance at steady-state for each condition is:

    Q_hvac_required = Q_envelope + Q_solar + Q_internal

where:
    Q_envelope = (T_outdoor_peak - T_setpoint) / R_oa
        Positive in summer (heat flows in, cooling needed)
        Negative in winter (heat flows out, heating needed)
    
    Q_solar = g_sol Ã— solar_peak_wm2
        Always positive (solar heat gain)
    
    Q_internal = occupancy + equipment + lighting
        Always positive (internal heat gains)

For COOLING: Q_hvac_required = max(0, Q_envelope + Q_solar + Q_internal)
For HEATING: Q_hvac_required = max(0, -(Q_envelope + Q_solar + Q_internal))
    (i.e., when total heat balance is negative, we need heating)

The HVAC must handle the WORST of cooling and heating across all conditions.
"""

import numpy as np
from typing import Dict
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# Design conditions (must match experiment weather_conditions)
# ============================================================================

DESIGN_CONDITIONS = {
    "hot_summer": {
        "T_outdoor_peak": 35.0,
        "solar_peak_wm2": 800.0,
        "description": "Peak cooling demand",
    },
    "cold_winter": {
        "T_outdoor_peak": -2.0,
        "solar_peak_wm2": 300.0,
        "description": "Peak heating demand",
    },
    "mild_shoulder": {
        "T_outdoor_peak": 22.0,
        "solar_peak_wm2": 500.0,
        "description": "Low-load baseline",
    },
}

T_SETPOINT = 22.0  # Midpoint of comfort range [20, 24]


def calibrate_hvac_capacity(template: Dict, config, logger_inst=None) -> Dict:
    """
    Calibrate (increase) Q_hvac_max if required to maintain comfort
    under all three design-day weather conditions.

    Performs a steady-state heat balance check for each condition,
    including:
      - Envelope heat transfer (was MISSING in v2)
      - Solar heat gain (now at 800 W/mÂ², matching experiment)
      - Internal heat gains (occupancy + equipment + lighting)

    Only increases Q_hvac_max; never decreases it.
    Stores comprehensive diagnostics under template['calibration'].

    Args:
        template: Building template dict (must have R_oa, g_sol, Q_hvac_max,
                  square_meters, etc.)
        config: CleanConfig dataclass with calibration parameters.
        logger_inst: Optional logger (falls back to module logger).

    Returns:
        Updated template dict.
    """
    log = logger_inst or logger

    try:
        if not getattr(config, 'hvac_calibration_enabled', True):
            return template

        sqm = float(template.get('square_meters', 0.0) or 0.0)
        if sqm <= 0:
            return template

        # --- Extract building parameters ---
        g_sol = float(template.get('g_sol', 0.0) or 0.0)
        R_oa = float(template.get('R_oa', 0.001) or 0.001)
        q_hvac_max = float(template.get('Q_hvac_max', 0.0) or 0.0)
        primary_use = str(template.get('primary_use', 'Unknown'))

        # --- Config parameters ---
        occ_gain_w = float(
            getattr(config, 'hvac_calibration_occupancy_gain_w_per_person', 100.0)
        )
        equip_gain_wm2 = float(
            getattr(config, 'hvac_calibration_equipment_gain_w_per_m2', 5.0)
        )
        light_gain_wm2 = float(
            getattr(config, 'hvac_calibration_lighting_gain_w_per_m2', 10.0)
        )
        safety = float(
            getattr(config, 'hvac_calibration_safety_factor', 1.10)
        )
        max_wm2 = float(
            getattr(config, 'hvac_calibration_max_w_per_m2', 200.0)
        )
        extreme_strategy = str(
            getattr(config, 'hvac_calibration_extreme_strategy', 'allow')
        ).lower().strip()

        # --- Internal gains at peak occupancy (always positive) ---
        # Match experiment internal gain model: n_people = sqm / 10
        n_people = sqm / 10.0
        Q_internal_peak_w = (
            n_people * occ_gain_w
            + sqm * equip_gain_wm2
            + sqm * light_gain_wm2
        )

        # --- Evaluate heat balance under each design condition ---
        condition_details = {}
        worst_required_w = 0.0
        worst_condition = None

        for cond_name, cond in DESIGN_CONDITIONS.items():
            T_out = cond["T_outdoor_peak"]
            solar_peak = cond["solar_peak_wm2"]

            # Envelope heat transfer (W)
            # Positive = heat flowing INTO building (outdoor warmer)
            # Negative = heat flowing OUT of building (outdoor cooler)
            Q_envelope_w = (T_out - T_SETPOINT) / R_oa

            # Solar gain (W) - always positive
            Q_solar_w = g_sol * solar_peak

            # Net heat balance (positive = cooling needed, negative = heating needed)
            Q_net_w = Q_envelope_w + Q_solar_w + Q_internal_peak_w

            # HVAC must handle the absolute value
            # (cooling when Q_net > 0, heating when Q_net < 0)
            Q_hvac_needed_w = abs(Q_net_w)

            # Apply safety factor
            Q_required_w = safety * Q_hvac_needed_w

            # Headroom ratio
            headroom_ratio = (
                Q_hvac_needed_w / q_hvac_max if q_hvac_max > 0 else float('inf')
            )

            mode = "cooling" if Q_net_w > 0 else "heating"

            condition_details[cond_name] = {
                "T_outdoor_peak": T_out,
                "solar_peak_wm2": solar_peak,
                "Q_envelope_kW": Q_envelope_w / 1000.0,
                "Q_solar_kW": Q_solar_w / 1000.0,
                "Q_internal_kW": Q_internal_peak_w / 1000.0,
                "Q_net_kW": Q_net_w / 1000.0,
                "Q_hvac_needed_kW": Q_hvac_needed_w / 1000.0,
                "Q_required_kW": Q_required_w / 1000.0,
                "headroom_ratio": headroom_ratio,
                "mode": mode,
                "saturated": headroom_ratio > 1.0,
            }

            if Q_required_w > worst_required_w:
                worst_required_w = Q_required_w
                worst_condition = cond_name

        # --- Calibration decision ---
        calibrated = False
        extreme = False

        calibration = template.get('calibration', {}) or {}
        calibration.update({
            'hvac_calibration_version': 'v3',
            'hvac_calibration_enabled': True,
            'hvac_calibration_primary_use': primary_use,
            'occupancy_gain_w_per_person': occ_gain_w,
            'equipment_gain_w_per_m2': equip_gain_wm2,
            'lighting_gain_w_per_m2': light_gain_wm2,
            'safety_factor': safety,
            'Q_internal_peak_kW': Q_internal_peak_w / 1000.0,
            'original_hvac_kW': q_hvac_max / 1000.0,
            'max_hvac_w_per_m2': max_wm2,
            'extreme_strategy': extreme_strategy,
            'worst_condition': worst_condition,
            'worst_required_kW': worst_required_w / 1000.0,
            'condition_details': condition_details,
        })

        # Store per-condition headroom ratios as top-level for easy filtering
        for cond_name, det in condition_details.items():
            calibration[f'headroom_{cond_name}'] = det['headroom_ratio']

        if worst_required_w > q_hvac_max:
            calibrated = True
            new_q_hvac_max = worst_required_w
            new_wm2 = new_q_hvac_max / sqm

            # Check if extreme
            if new_wm2 > max_wm2:
                extreme = True
                if extreme_strategy == 'exclude':
                    template['milp_ready'] = False
                    calibration['excluded_due_to_extreme_hvac'] = True
                # if 'allow', keep the value and flag it

            template['Q_hvac_max'] = float(new_q_hvac_max)
            template['Q_hvac_per_m2'] = float(new_q_hvac_max / sqm)

        calibration['hvac_capacity_calibrated'] = bool(calibrated)
        calibration['hvac_capacity_extreme'] = bool(extreme)
        calibration['calibrated_hvac_kW'] = float(
            template.get('Q_hvac_max', q_hvac_max) / 1000.0
        )
        calibration['calibrated_hvac_wm2'] = float(
            template.get('Q_hvac_max', q_hvac_max) / sqm
        )

        # Recompute headroom ratios after calibration
        final_hvac = float(template.get('Q_hvac_max', q_hvac_max))
        for cond_name, det in condition_details.items():
            det['headroom_ratio_final'] = (
                det['Q_hvac_needed_kW'] * 1000.0 / final_hvac
                if final_hvac > 0 else float('inf')
            )
            calibration[f'headroom_final_{cond_name}'] = det['headroom_ratio_final']

        template['calibration'] = calibration

        # Compact flags (easy filtering)
        flags = template.get('estimation_flags', {}) or {}
        flags['hvac_capacity_calibrated'] = bool(calibrated)
        flags['hvac_capacity_extreme'] = bool(extreme)
        template['estimation_flags'] = flags

        if calibrated:
            old_kw = q_hvac_max / 1000.0
            new_kw = template['Q_hvac_max'] / 1000.0
            worst_det = condition_details[worst_condition]
            log.info(
                f"Building {template.get('building_id')}: "
                f"Calibrated Q_hvac_max from {old_kw:.1f} kW to {new_kw:.1f} kW "
                f"(worst={worst_condition}: "
                f"env={worst_det['Q_envelope_kW']:+.1f} kW, "
                f"sol={worst_det['Q_solar_kW']:.1f} kW, "
                f"int={worst_det['Q_internal_kW']:.1f} kW, "
                f"mode={worst_det['mode']}, extreme={extreme})"
            )

        return template

    except Exception as e:
        # Calibration should never crash preprocessing
        log.warning(
            f"HVAC calibration failed for building "
            f"{template.get('building_id')}: {e}"
        )
        return template


# ============================================================================
# Standalone utility: compute headroom ratios for existing templates
# ============================================================================

def compute_headroom_ratios(template: Dict) -> Dict[str, float]:
    """
    Compute HVAC headroom ratios for a building template WITHOUT
    modifying it. Useful for post-hoc analysis of existing templates.

    Returns dict with:
        headroom_hot_summer, headroom_cold_winter, headroom_mild_shoulder,
        worst_headroom, worst_condition
    """
    sqm = float(template.get('square_meters', 1.0))
    g_sol = float(template.get('g_sol', 0.0) or 0.0)
    R_oa = float(template.get('R_oa', 0.001) or 0.001)
    Q_hvac_max = float(template.get('Q_hvac_max', 1.0))

    # Internal gains (same model as optimizer)
    n_people = sqm / 10.0
    Q_internal = n_people * 100.0 + sqm * 5.0 + sqm * 10.0

    ratios = {}
    worst_ratio = 0.0
    worst_cond = None

    for cond_name, cond in DESIGN_CONDITIONS.items():
        T_out = cond["T_outdoor_peak"]
        solar_peak = cond["solar_peak_wm2"]

        Q_env = (T_out - T_SETPOINT) / R_oa
        Q_sol = g_sol * solar_peak
        Q_net = Q_env + Q_sol + Q_internal
        Q_needed = abs(Q_net)

        ratio = Q_needed / Q_hvac_max if Q_hvac_max > 0 else float('inf')
        ratios[f'headroom_{cond_name}'] = ratio

        if ratio > worst_ratio:
            worst_ratio = ratio
            worst_cond = cond_name

    ratios['worst_headroom'] = worst_ratio
    ratios['worst_condition'] = worst_cond
    ratios['is_saturated_any'] = worst_ratio > 1.0
    ratios['has_precool_room'] = worst_ratio < 0.85

    return ratios
