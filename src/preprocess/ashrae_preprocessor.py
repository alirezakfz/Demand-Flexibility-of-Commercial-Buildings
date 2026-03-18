"""
src/preprocess/ashrae_preprocessor.py
ASHRAE Great Energy Predictor III - Enhanced Preprocessing Module
Version 3.0.0 - Standards-Aligned Parameter Estimation

Key Fixes in v2.2.0:
- Fixed R_ma calculation to ensure Ãâ€ž_mass > Ãâ€ž_air (proper 2R2C physics)
- Simplified C_air calculation (removed problematic sqrt scaling)
- Aligned thermal mass values with validation ranges
- Improved floor count estimation for unreliable ASHRAE data
- Better construction classification

Author: Enhanced for Smart TCL Dataset Generation
Date: February 2026
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import yaml
from dataclasses import dataclass, asdict
import logging
from datetime import datetime, timedelta
import warnings
from tqdm import tqdm
from .hvac_calibration_v3 import calibrate_hvac_capacity
warnings.filterwarnings('ignore')


PREPROCESSOR_VERSION = "3.2.0"

# ============================================================================
# TYPE-SPECIFIC INTERNAL HEAT GAINS (W/m²)
# ============================================================================
# Realistic distributions for peak internal gains by building type.
# These replace the fixed 25 W/m² assumption in the optimizer.
# Values represent combined occupancy, equipment, and lighting loads.
#
# Sources: ASHRAE 90.1, COMNET, DOE Reference Buildings
# ============================================================================
INTERNAL_GAIN_DISTRIBUTIONS = {
    'Office':                          {'mean': 40.0, 'std': 8.0},
    'Education':                       {'mean': 25.0, 'std': 5.0},
    'Healthcare':                      {'mean': 55.0, 'std': 12.0},
    'Warehouse/storage':               {'mean':  8.0, 'std': 3.0},
    'Retail':                          {'mean': 30.0, 'std': 8.0},
    'Lodging/residential':             {'mean': 18.0, 'std': 5.0},
    'Public services':                 {'mean': 30.0, 'std': 7.0},
    'Entertainment/public assembly':   {'mean': 35.0, 'std': 10.0},
    'Food sales and service':          {'mean': 45.0, 'std': 10.0},
    'Parking':                         {'mean':  5.0, 'std': 2.0},
    'Manufacturing/industrial':        {'mean': 25.0, 'std': 8.0},
    'Other':                           {'mean': 25.0, 'std': 8.0},
}

# ============================================================================
# HVAC OVERSIZING DISTRIBUTION
# ============================================================================
# Real-world HVAC systems are typically oversized by 10-50%.
# References:
#   - Djunaedy et al. (2011): median oversizing ~30%, 90th pct ~60%
#   - Dominguez-Muñoz et al. (2010): typical 10-40% for well-designed systems
#   - ASHRAE Journal (2017): average commercial oversizing 25-35%
# v3.1: Tightened further to reduce HVAC headroom that masks flexibility
#   differences between deterministic and stochastic optimization.
#   Djunaedy's 1.30 median INCLUDES design safety factors; our pipeline
#   applies safety separately (Stage 3), so oversizing on top should be
#   lower (1.10-1.20). This represents buildings at the lower end of
#   observed oversizing — the regime where DR flexibility is most relevant.
# ============================================================================
HVAC_OVERSIZE_DISTRIBUTION = {'mean': 1.15, 'std': 0.08, 'min': 1.02, 'max': 1.35}

# ============================================================================
# STANDARDS-ALIGNED HVAC CAPACITY RANGES (W/m²)
# ============================================================================
# Installed cooling/heating capacity density by building type.
# Sources:
#   - ASHRAE Handbook—HVAC Applications, Ch. 3-6 (commercial load guidelines)
#   - DOE Reference Buildings (EnergyPlus autosize results)
#   - HVAC rule of thumb: 1 ton/500-600 sqft = 70-84 W/m² base
#   - Engineering Pro Guides HVAC Calculator (validated ranges)
# v3.1: Tightened upper bounds to match DOE autosize + realistic oversizing.
#   DOE Medium Office autosizes at 85 W/m²; with 30% oversizing → ~110.
#   Previous upper bounds (130-200) allowed unrealistic headroom that
#   prevented HVAC constraints from binding during peak DR events.
# ============================================================================
HVAC_CAPACITY_RANGES_WM2 = {
    'Office':                        (40, 100),   # DOE ref: 68-85 + modest oversize
    'Education':                     (35,  95),   # DOE ref: 79-92 base
    'Healthcare':                    (60, 150),   # DOE ref: 134 (high ventilation)
    'Warehouse/storage':             (10,  40),   # DOE ref: 22 base
    'Retail':                        (40, 100),   # DOE ref: 73 base
    'Lodging/residential':           (30,  80),   # DOE ref: 63-71 base
    'Public services':               (40, 100),   # Similar to office
    'Entertainment/public assembly': (45, 120),   # Higher occupancy peaks
    'Food sales and service':        (70, 170),   # Kitchen heat loads
    'Parking':                       (10,  30),   # Minimal
    'Manufacturing/industrial':      (25,  80),   # Process-dependent
    'Other':                         (35, 100),   # Generic commercial
}

# ============================================================================
# CLIMATE ZONE REFERENCE DATA
# ============================================================================
SITE_CLIMATE_ZONES = {
    0: {'location': 'Site_0', 'koppen': 'Cfa', 'latitude': 25.8, 'climate_class': 'hot'},
    1: {'location': 'Site_1', 'koppen': 'BSh', 'latitude': 32.8, 'climate_class': 'hot'},
    2: {'location': 'Site_2', 'koppen': 'Dfa', 'latitude': 33.6, 'climate_class': 'mixed'},
    3: {'location': 'Site_3', 'koppen': 'Dfa', 'latitude': 37.9, 'climate_class': 'mixed'},
    4: {'location': 'Site_4', 'koppen': 'Cfa', 'latitude': 30.3, 'climate_class': 'hot'},
    5: {'location': 'Site_5', 'koppen': 'Cfa', 'latitude': 34.9, 'climate_class': 'mixed'},
    6: {'location': 'Site_6', 'koppen': 'BSk', 'latitude': 39.8, 'climate_class': 'mixed'},
    7: {'location': 'Site_7', 'koppen': 'Cfb', 'latitude': 45.6, 'climate_class': 'mixed'},
    8: {'location': 'Site_8', 'koppen': 'Dfa', 'latitude': 41.9, 'climate_class': 'cold'},
    9: {'location': 'Site_9', 'koppen': 'Dfb', 'latitude': 44.9, 'climate_class': 'cold'},
    10: {'location': 'Site_10', 'koppen': 'Cfa', 'latitude': 36.1, 'climate_class': 'mixed'},
    11: {'location': 'Site_11', 'koppen': 'Cfb', 'latitude': 51.5, 'climate_class': 'cold'},
    12: {'location': 'Site_12', 'koppen': 'Cfb', 'latitude': 53.4, 'climate_class': 'cold'},
    13: {'location': 'Site_13', 'koppen': 'Cfa', 'latitude': 38.6, 'climate_class': 'mixed'},
    14: {'location': 'Site_14', 'koppen': 'Cfb', 'latitude': 48.8, 'climate_class': 'mixed'},
    15: {'location': 'Site_15', 'koppen': 'Dfb', 'latitude': 45.5, 'climate_class': 'cold'},
}


@dataclass
class CleanConfig:
    """Configuration for data cleaning thresholds"""
    # Weather cleaning
    air_temp_min: float = -30.0
    air_temp_max: float = 55.0
    dew_temp_min: float = -40.0
    dew_temp_max: float = 35.0
    max_interpolate_hours: int = 3
    
    # Meter cleaning
    min_nonzero_fraction: float = 0.10
    max_zeros_consec_hours: int = 24
    outlier_iqr_factor: float = 3.0
    outlier_cap_percentile: float = 99

    # Building selection
    min_duration_days: int = 365
    min_square_meters: float = 100.0

    # MILP-specific requirements
    min_duration_days_for_milp: int = 90
    max_missing_frac_for_milp: float = 0.05
    max_zeros_frac_for_milp: float = 0.30
    min_weather_coverage_for_milp: float = 0.95

    # RC validation parameters
    rc_validation_enabled: bool = True
    tau_air_range: Tuple[float, float] = (0.5, 50.0)  # hours
    tau_mass_range: Tuple[float, float] = (2.0, 300.0)  # hours - relaxed lower bound

    hvac_correlation_threshold: float = 0.3
    hvac_safety_margin_pct: float = 20.0

    confidence_min_for_milp: float = 0.5

    # Solar radiation
    use_latitude_correction: bool = True

    hvac_calibration_enabled: bool = True
    hvac_calibration_solar_peak_wm2: float = 600.0
    hvac_calibration_occupancy_gain_w_per_person: float = 100.0
    hvac_calibration_equipment_gain_w_per_m2: float = 5.0
    hvac_calibration_lighting_gain_w_per_m2: float = 10.0
    hvac_calibration_safety_factor: float = 1.10
    hvac_calibration_max_w_per_m2: float = 200.0
    hvac_calibration_extreme_strategy: str = "allow"


class ASHRAEPreprocessor:
    """Main preprocessing pipeline for ASHRAE GEPIII data"""
    
    def __init__(self, raw_data_root: Path, output_root: Path, 
                 config: CleanConfig, logger: Optional[logging.Logger] = None,
                 resume: bool = False):
        """
        Initialize preprocessor.
        
        Args:
            raw_data_root: Path to raw ASHRAE GEPIII data
            output_root: Path for processed output
            config: Cleaning configuration
            logger: Logger instance (optional)
            resume: If True, skip already processed buildings
        """
        self.raw_root = Path(raw_data_root)
        self.output_root = Path(output_root)
        self.config = config
        self.resume = resume
        
        # Setup logger
        self.logger = logger if logger else self._setup_default_logger()
        
        # Create output directories
        self.weather_dir = self.output_root / "weather"
        self.meter_dir = self.output_root / "meter"
        self.building_dir = self.output_root / "buildings"
        self.approved_dir = self.output_root / "approved"
        self.checkpoint_dir = self.output_root / "checkpoints"
        
        for d in [self.weather_dir, self.meter_dir, self.building_dir, 
                  self.approved_dir, self.checkpoint_dir]:
            d.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Initialized preprocessor v{PREPROCESSOR_VERSION}")
        self.logger.info(f"Raw data: {self.raw_root}")
        self.logger.info(f"Output: {self.output_root}")
        self.logger.info(f"Resume mode: {self.resume}")
    
    def _to_native_types(self, obj):
        """
        Recursively convert numpy/pandas types to native Python types.
        """
        import numpy as np
        import pandas as pd
        
        if isinstance(obj, dict):
            return {key: self._to_native_types(value) for key, value in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._to_native_types(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, (np.str_, np.unicode_)):
            return str(obj)
        elif isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        elif isinstance(obj, pd.Series):
            return obj.tolist()
        elif pd.isna(obj):
            return None
        else:
            return obj

    def _setup_default_logger(self) -> logging.Logger:
        """Setup default logger if none provided"""
        logger = logging.getLogger(__name__)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger

    def load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load raw ASHRAE GEPIII CSV files"""
        self.logger.info("Loading raw ASHRAE data...")
        
        # Load building metadata
        buildings = pd.read_csv(self.raw_root / "building_metadata.csv")
        self.logger.info(f"Loaded {len(buildings)} buildings")
        
        # Load weather data
        weather_train = pd.read_csv(self.raw_root / "weather_train.csv")
        weather_test = pd.read_csv(self.raw_root / "weather_test.csv")
        weather = pd.concat([weather_train, weather_test], ignore_index=True)
        weather['timestamp'] = pd.to_datetime(weather['timestamp'])
        self.logger.info(f"Loaded {len(weather)} weather records from {weather['site_id'].nunique()} sites")
        
        # Load meter readings (electricity only)
        meter_train = pd.read_csv(self.raw_root / "train.csv")
        meter_train['timestamp'] = pd.to_datetime(meter_train['timestamp'])
        self.logger.info(f"Loaded {len(meter_train)} meter readings")
        
        return buildings, weather, meter_train

    def clean_weather_data(self, weather_df: pd.DataFrame) -> Dict[int, pd.DataFrame]:
        """Clean and process weather data per site with enhanced solar estimation"""
        self.logger.info("=" * 70)
        self.logger.info("STAGE 1: Cleaning weather data")
        self.logger.info("=" * 70)
        
        cleaned_sites = {}
        site_ids = sorted(weather_df['site_id'].unique())
        
        for site_id in tqdm(site_ids, desc="Processing sites"):
            # Check if already processed (resume mode)
            output_path = self.weather_dir / f"site_{site_id:04d}.csv"
            if self.resume and output_path.exists():
                self.logger.info(f"Site {site_id}: Skipping (already processed)")
                cleaned_sites[site_id] = pd.read_csv(output_path, parse_dates=['timestamp'])
                continue
            
            site_data = weather_df[weather_df['site_id'] == site_id].copy()
            site_data = site_data.sort_values('timestamp')
            
            # Create hourly index
            start_time = site_data['timestamp'].min()
            end_time = site_data['timestamp'].max()
            hourly_index = pd.date_range(start=start_time, end=end_time, freq='H')
            
            # Reindex to hourly
            site_data = site_data.set_index('timestamp').reindex(hourly_index)
            site_data.index.name = 'timestamp'
            site_data['site_id'] = site_id
            
            # Clean air temperature
            site_data['air_temperature'] = self._clean_temperature(
                site_data['air_temperature'],
                self.config.air_temp_min,
                self.config.air_temp_max,
                'air_temperature'
            )
            
            # Clean dew temperature
            site_data['dew_temperature'] = self._clean_temperature(
                site_data['dew_temperature'],
                self.config.dew_temp_min,
                self.config.dew_temp_max,
                'dew_temperature'
            )
            
            # Get climate zone info
            climate_info = SITE_CLIMATE_ZONES.get(site_id, {
                'latitude': 40.0, 
                'climate_class': 'mixed',
                'koppen': 'Unknown'
            })
            
            # Estimate solar radiation (enhanced with latitude)
            if 'cloud_coverage' in site_data.columns:
                site_data['Q_solar'] = self._estimate_solar_radiation_v2(
                    site_data.reset_index()['timestamp'],
                    site_data['cloud_coverage'],
                    climate_info['latitude'],
                    site_id
                )
            else:
                self.logger.warning(f"Site {site_id}: No cloud coverage data, setting Q_solar=0")
                site_data['Q_solar'] = 0.0
            
            # Fill other weather variables
            if 'wind_speed' in site_data.columns:
                site_data['wind_speed'] = site_data['wind_speed'].fillna(0.0).clip(lower=0)
            else:
                site_data['wind_speed'] = 0.0
            
            if 'sea_level_pressure' in site_data.columns:
                site_data['sea_level_pressure'] = site_data['sea_level_pressure'].fillna(1013.25)
            else:
                site_data['sea_level_pressure'] = 1013.25
            
            # Add climate metadata
            site_data['climate_zone'] = climate_info['koppen']
            site_data['latitude'] = climate_info['latitude']
            
            # Calculate quality metrics
            total_hours = len(site_data)
            missing_air_temp = site_data['air_temperature'].isna().sum()
            coverage = 1 - (missing_air_temp / total_hours)
            
            site_data = site_data.reset_index()
            
            if coverage >= self.config.min_weather_coverage_for_milp:
                site_data.to_csv(output_path, index=False)
                cleaned_sites[site_id] = site_data
                self.logger.info(
                    f"Site {site_id}: Cleaned {len(site_data)} hours, "
                    f"coverage={coverage:.2%}, lat={climate_info['latitude']:.1f}Ã‚Â°"
                )
            else:
                self.logger.warning(f"Site {site_id}: Low coverage ({coverage:.2%}), excluded")
        
        # Save checkpoint
        checkpoint = {
            'stage': 'weather_cleaning',
            'timestamp': datetime.now().isoformat(),
            'sites_processed': len(cleaned_sites),
            'sites_total': len(site_ids)
        }
        with open(self.checkpoint_dir / 'weather_checkpoint.yaml', 'w') as f:
            yaml.safe_dump(checkpoint, f)
        
        return cleaned_sites

    def _clean_temperature(self, series: pd.Series, min_val: float, max_val: float, 
                          name: str) -> pd.Series:
        """Clean temperature series with bounds and interpolation"""
        original_missing = series.isna().sum()
        
        # Apply bounds
        series = series.clip(lower=min_val, upper=max_val)
        
        # Interpolate small gaps
        max_gap = self.config.max_interpolate_hours
        series = series.interpolate(method='linear', limit=max_gap, limit_direction='both')
        
        final_missing = series.isna().sum()
        
        if original_missing > 0:
            self.logger.debug(
                f"{name}: {original_missing} missing Ã¢â€ â€™ {final_missing} after interpolation"
            )
        
        return series

    def _estimate_solar_radiation_v2(self, timestamps: pd.Series, cloud_coverage: pd.Series,
                                     latitude: float, site_id: int) -> pd.Series:
        """
        Enhanced solar radiation estimation with latitude correction.
        """
        if not self.config.use_latitude_correction:
            return self._estimate_solar_radiation_simple(timestamps, cloud_coverage)
        
        cloud_missing_frac = cloud_coverage.isna().sum() / len(cloud_coverage)
        
        if cloud_missing_frac > 0.5:
            self.logger.warning(
                f"Site {site_id}: {cloud_missing_frac*100:.1f}% cloud coverage missing, "
                f"using clear-sky model"
            )
            return self._estimate_solar_clear_sky(timestamps, latitude)
        
        hour_of_day = timestamps.dt.hour
        day_of_year = timestamps.dt.dayofyear
        
        # Solar declination angle (degrees)
        delta = 23.45 * np.sin(np.radians((360 / 365) * (284 + day_of_year)))
        
        # Hour angle (degrees from solar noon)
        omega = 15 * (hour_of_day - 12)
        
        # Solar altitude angle
        lat_rad = np.radians(latitude)
        delta_rad = np.radians(delta)
        omega_rad = np.radians(omega)
        
        sin_alpha = (
            np.sin(lat_rad) * np.sin(delta_rad) +
            np.cos(lat_rad) * np.cos(delta_rad) * np.cos(omega_rad)
        )
        sin_alpha = np.clip(sin_alpha, 0, 1)
        
        # Extraterrestrial radiation
        I_0 = 1367  # W/mÃ‚Â²
        I_ext = I_0 * sin_alpha
        
        # Clear sky radiation
        I_clear = np.where(
            sin_alpha > 0.1,
            I_ext * (0.7 ** (1 / (sin_alpha + 0.01))),
            0
        )
        
        # Cloud coverage handling
        cloud_filled = cloud_coverage.copy()
        cloud_filled = cloud_filled.interpolate(method='linear', limit=3, limit_direction='both')
        median_cloud = cloud_coverage.median()
        if pd.isna(median_cloud):
            median_cloud = 5.0
        cloud_filled = cloud_filled.fillna(median_cloud)
        
        cloud_fraction = cloud_filled / 9.0
        cloud_fraction = cloud_fraction.clip(0, 1)
        
        I_actual = I_clear * (1 - 0.75 * cloud_fraction)
        I_actual = np.clip(I_actual, 0, None)
        
        Q_solar = pd.Series(I_actual, index=timestamps.index)
        Q_solar = Q_solar.fillna(0.0)
        
        if Q_solar.max() > 1500:
            self.logger.warning(
                f"Site {site_id}: Solar radiation exceeds 1500 W/mÃ‚Â², capping to 1200 W/mÃ‚Â²"
            )
            Q_solar = Q_solar.clip(upper=1200)
        
        return Q_solar

    def _estimate_solar_clear_sky(self, timestamps: pd.Series, latitude: float) -> pd.Series:
        """Pure clear-sky solar radiation model (no cloud data)."""
        hour_of_day = timestamps.dt.hour
        day_of_year = timestamps.dt.dayofyear
        
        delta = 23.45 * np.sin(np.radians((360 / 365) * (284 + day_of_year)))
        omega = 15 * (hour_of_day - 12)
        
        lat_rad = np.radians(latitude)
        delta_rad = np.radians(delta)
        omega_rad = np.radians(omega)
        
        sin_alpha = (
            np.sin(lat_rad) * np.sin(delta_rad) +
            np.cos(lat_rad) * np.cos(delta_rad) * np.cos(omega_rad)
        )
        sin_alpha = np.clip(sin_alpha, 0, 1)
        
        I_0 = 1367
        I_ext = I_0 * sin_alpha
        
        I_clear = np.where(
            sin_alpha > 0.1,
            I_ext * (0.7 ** (1 / (sin_alpha + 0.01))),
            0
        )
        
        I_typical = I_clear * 0.7
        Q_solar = pd.Series(np.clip(I_typical, 0, None), index=timestamps.index)
        
        return Q_solar

    def _estimate_solar_radiation_simple(self, timestamps: pd.Series, 
                                        cloud_coverage: pd.Series) -> pd.Series:
        """Simple solar radiation model (fallback)."""
        hour_of_day = timestamps.dt.hour
        day_of_year = timestamps.dt.dayofyear
        
        max_solar = 1000.0
        
        solar_angle = (hour_of_day - 6) * np.pi / 12
        daytime_fraction = np.maximum(0, np.sin(solar_angle))
        
        seasonal_factor = 0.7 + 0.3 * np.sin((day_of_year - 81) * 2 * np.pi / 365)
        
        clear_sky_rad = max_solar * daytime_fraction * seasonal_factor
        
        cloud_filled = cloud_coverage.fillna(5.0)
        cloud_factor = 1 - (cloud_filled / 9 * 0.75)
        cloud_factor = cloud_factor.clip(0, 1)
        
        Q_solar = clear_sky_rad * cloud_factor
        Q_solar = np.clip(Q_solar, 0, None)
        
        return pd.Series(Q_solar, index=timestamps.index)

    def clean_meter_data(self, meter_df: pd.DataFrame, 
                        buildings_df: pd.DataFrame) -> Dict[int, pd.DataFrame]:
        """Clean and validate meter readings per building"""
        self.logger.info("=" * 70)
        self.logger.info("STAGE 2: Cleaning meter data")
        self.logger.info("=" * 70)
        
        # Filter for electricity only (meter type 0)
        meter_df = meter_df[meter_df['meter'] == 0].copy()
        self.logger.info(f"Filtered to {len(meter_df)} electricity readings")
        
        cleaned_buildings = {}
        building_ids = sorted(meter_df['building_id'].unique())
        
        for building_id in tqdm(building_ids, desc="Processing buildings"):
            output_path = self.meter_dir / f"building_{building_id:04d}.csv"
            if self.resume and output_path.exists():
                cleaned_buildings[building_id] = pd.read_csv(output_path, parse_dates=['timestamp'])
                continue
            
            building_data = meter_df[meter_df['building_id'] == building_id].copy()
            building_data = building_data.sort_values('timestamp')
            
            building_info = buildings_df[buildings_df['building_id'] == building_id]
            if len(building_info) == 0:
                continue
            building_info = building_info.iloc[0]
            
            square_feet = building_info.get('square_feet', 0)
            if pd.isna(square_feet) or square_feet == 0:
                continue
            square_meters = square_feet * 0.092903
            
            if square_meters < self.config.min_square_meters:
                continue
            
            building_data = building_data[building_data['meter_reading'] >= 0]
            
            duration_hours = (building_data['timestamp'].max() - 
                            building_data['timestamp'].min()).total_seconds() / 3600
            duration_days = duration_hours / 24
            
            if duration_days < self.config.min_duration_days:
                continue
            
            building_data = self._remove_long_zero_stretches(building_data)
            building_data = self._remove_outliers(building_data)
            
            nonzero_frac = (building_data['meter_reading'] > 0).mean()
            zero_frac = (building_data['meter_reading'] == 0).mean()
            
            is_milp_ready = (
                duration_days >= self.config.min_duration_days_for_milp and
                zero_frac <= self.config.max_zeros_frac_for_milp and
                nonzero_frac >= self.config.min_nonzero_fraction
            )
            
            if is_milp_ready:
                building_data['building_id'] = building_id
                building_data['square_meters'] = square_meters
                
                building_data.to_csv(output_path, index=False)
                cleaned_buildings[building_id] = building_data
                
                self.logger.info(
                    f"Building {building_id}: {len(building_data)} readings, "
                    f"{duration_days:.0f} days, nonzero={nonzero_frac:.2%}"
                )
        
        checkpoint = {
            'stage': 'meter_cleaning',
            'timestamp': datetime.now().isoformat(),
            'buildings_processed': len(cleaned_buildings),
            'buildings_total': len(building_ids)
        }
        with open(self.checkpoint_dir / 'meter_checkpoint.yaml', 'w') as f:
            yaml.safe_dump(checkpoint, f)
        
        return cleaned_buildings

    def _remove_long_zero_stretches(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove periods with long stretches of zero readings"""
        readings = df['meter_reading'].values
        is_zero = (readings == 0)
        
        zero_starts = np.where(~is_zero[:-1] & is_zero[1:])[0] + 1
        zero_ends = np.where(is_zero[:-1] & ~is_zero[1:])[0] + 1
        
        if len(is_zero) > 0 and is_zero[0]:
            zero_starts = np.concatenate([[0], zero_starts])
        if len(is_zero) > 0 and is_zero[-1]:
            zero_ends = np.concatenate([zero_ends, [len(is_zero)]])
        
        mask = np.ones(len(df), dtype=bool)
        for start, end in zip(zero_starts, zero_ends):
            if end - start >= self.config.max_zeros_consec_hours:
                mask[start:end] = False
        
        return df[mask].copy()

    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove outliers using IQR method"""
        readings = df['meter_reading'].values
        
        if len(readings) == 0:
            return df
        
        Q1 = np.percentile(readings, 25)
        Q3 = np.percentile(readings, 75)
        IQR = Q3 - Q1
        
        if IQR == 0:
            return df
        
        lower_bound = Q1 - self.config.outlier_iqr_factor * IQR
        upper_bound = Q3 + self.config.outlier_iqr_factor * IQR
        
        p99 = np.percentile(readings, self.config.outlier_cap_percentile)
        upper_bound = min(upper_bound, p99)
        
        mask = (readings >= max(0, lower_bound)) & (readings <= upper_bound)
        
        return df[mask].copy()

    def generate_building_templates(self, buildings_df: pd.DataFrame,
                                   cleaned_meters: Dict[int, pd.DataFrame],
                                   cleaned_weather: Dict[int, pd.DataFrame]) -> List[Dict]:
        """Generate building templates with enhanced RC parameter estimation."""
        self.logger.info("=" * 70)
        self.logger.info("STAGE 3: Generating building templates")
        self.logger.info("=" * 70)
        
        approved_buildings = []
        
        for building_id, meter_data in tqdm(cleaned_meters.items(), desc="Creating templates"):
            template_path = self.building_dir / f"building_{building_id:04d}.yaml"
            if self.resume and template_path.exists():
                with open(template_path, 'r') as f:
                    template = yaml.safe_load(f)
                approved_buildings.append(template)
                continue
            
            building_info = buildings_df[buildings_df['building_id'] == building_id]
            if len(building_info) == 0:
                continue
            building_info = building_info.iloc[0]
            
            site_id = int(building_info['site_id'])
            
            if site_id not in cleaned_weather:
                self.logger.warning(
                    f"Building {building_id}: Site {site_id} has no clean weather, skipped"
                )
                continue
            
            weather_data = cleaned_weather[site_id]
            
            try:
                template = self._create_building_template(
                    building_id, building_info, meter_data, weather_data, site_id
                )
                
                with open(template_path, 'w') as f:
                    yaml.dump(
                        template, 
                        f, 
                        default_flow_style=False, 
                        sort_keys=False,
                        allow_unicode=True
                    )
                
                approved_buildings.append(template)
                
                confidence = template.get('confidence_score', 0.0)
                category = template.get('building_category', 'unknown')
                self.logger.info(
                    f"Building {building_id}: {category}, "
                    f"confidence={confidence:.2f}, "
                    f"Ãâ€ž_air={template.get('tau_air_hours', 0):.1f}h, "
                    f"Ãâ€ž_mass={template.get('tau_mass_hours', 0):.1f}h"
                )
                
            except Exception as e:
                self.logger.error(f"Building {building_id}: Template generation failed - {e}")
                import traceback
                self.logger.debug(traceback.format_exc())
                continue
        
        return approved_buildings

    def _create_building_template(self, building_id: int, building_info: pd.Series,
                                  meter_data: pd.DataFrame, weather_data: pd.DataFrame,
                                  site_id: int) -> Dict:
        """Create a complete building template with all estimates"""
        
        # Extract basic info with NaN handling
        square_feet = building_info.get('square_feet', 1000)
        square_feet = 1000 if pd.isna(square_feet) else square_feet
        square_meters = float(square_feet * 0.092903)
        
        floor_count = building_info.get('floor_count', np.nan)
        floor_count = 1 if pd.isna(floor_count) else int(floor_count)
        
        year_built = building_info.get('year_built', np.nan)
        year_built = 1980 if pd.isna(year_built) else int(year_built)
        
        primary_use = building_info.get('primary_use', 'Office')
        primary_use = 'Office' if pd.isna(primary_use) else str(primary_use)
        
        # Get climate info
        climate_info = SITE_CLIMATE_ZONES.get(site_id, {
            'koppen': 'Unknown',
            'latitude': 40.0,
            'climate_class': 'mixed'
        })
        
        # Categorize building
        building_category = self._categorize_building(square_meters, primary_use)
        
        # Estimate RC parameters (FIXED VERSION)
        rc_params = self._estimate_rc_parameters_v2(
            building_info, climate_info['climate_class'], square_meters
        )
        
        # Estimate HVAC capacity
        hvac_params = self._estimate_hvac_capacity_v2(
            building_info, meter_data, weather_data
        )
        
        # Extract occupancy patterns
        occupancy_patterns = self._extract_occupancy_patterns_v2(
            meter_data, primary_use
        )
        
        # Estimate window-wall ratio
        wwr = self._estimate_window_wall_ratio(building_info)
        
        # Calculate HDD/CDD bins
        hdd, cdd = self._calculate_hdd_cdd_bins(weather_data)
        
        # Calculate confidence score
        confidence_score = self._calculate_confidence_score(
            building_info, meter_data, weather_data, rc_params, hvac_params
        )

        # Calculate effective solar aperture
        # Reuse the corrected wall_area from the RC estimation (footprint-based)
        # instead of recomputing with the old total-area perimeter.
        wall_area_corrected = rc_params['wall_area']
        window_area = wall_area_corrected * wwr  # wwr already estimated

        # Solar parameters
        shgc = 0.7  # Solar heat gain coefficient (typical commercial glazing)
        frame_factor = 0.9  # Frame/obstruction reduction

        # Effective solar aperture
        g_sol = window_area * shgc * frame_factor  # W per (W/mÂ²)
        
        # ================================================================
        # v2.3: Type-specific internal heat gains
        # ================================================================
        # Sample from building-type distribution to create realistic
        # diversity in thermal loads across the building stock.
        igain_dist = INTERNAL_GAIN_DISTRIBUTIONS.get(
            primary_use, INTERNAL_GAIN_DISTRIBUTIONS['Other']
        )
        rng_ig = np.random.RandomState(seed=int(building_id) + 3000)
        internal_gain_wm2 = float(rng_ig.normal(igain_dist['mean'], igain_dist['std']))
        internal_gain_wm2 = float(np.clip(internal_gain_wm2, 3.0, 100.0))
        
        # Decompose into component gains for optimizer compatibility:
        # Q_internal = occupancy × (n_people × occ_gain + sqm × equip + sqm × light)
        # With n_people = sqm/10, this equals:
        # Q_internal = occupancy × sqm × (occ_gain/10 + equip + light)
        # We want: occ_gain/10 + equip + light = internal_gain_wm2
        #
        # For high-gain types (>10 W/m²): keep occupancy at 100 W/person,
        #   split remainder 60/40 between equipment and lighting.
        # For low-gain types (≤10 W/m²): scale ALL components proportionally
        #   to hit the target exactly.
        if internal_gain_wm2 > 10.0:
            occupancy_gain_per_person = 100.0  # W/person (standard ASHRAE)
            remaining_wm2 = internal_gain_wm2 - 10.0
            equipment_gain_wm2 = remaining_wm2 * 0.6
            lighting_gain_wm2 = remaining_wm2 * 0.4
        else:
            # Scale all components to hit target
            scale = internal_gain_wm2 / 25.0  # 25 W/m² is the default total
            occupancy_gain_per_person = 100.0 * scale  # reduced occupancy gain
            equipment_gain_wm2 = 5.0 * scale
            lighting_gain_wm2 = 10.0 * scale
        
        # Build template
        template = {
            'preprocessor_version': PREPROCESSOR_VERSION,
            'building_id': int(building_id),
            'site_id': int(site_id),
            'primary_use': str(primary_use),
            'building_category': str(building_category),
            'square_meters': float(square_meters),
            'floor_count': int(floor_count),
            'floor_count_estimated': int(rc_params.get('floor_count_estimated', floor_count)),
            'year_built': int(year_built),
            
            # RC parameters
            'C_m': float(rc_params['C_m']),
            'C_a': float(rc_params['C_a']),
            'R_oa': float(rc_params['R_oa']),
            'R_ma': float(rc_params['R_ma']),
            'tau_air_hours': float(rc_params['tau_air_hours']),
            'tau_mass_hours': float(rc_params['tau_mass_hours']),
            'construction_class': str(rc_params['construction_class']),
            'u_value_estimate': float(rc_params['u_value_estimate']),
            
            # Diagnostic fields
            'C_m_per_m2': float(rc_params['C_m'] / square_meters),
            'C_a_per_m2': float(rc_params['C_a'] / square_meters),
            'tau_mass_multiplier': float(rc_params.get('tau_mass_multiplier', 0)),
            'footprint_area': float(rc_params.get('footprint_area', square_meters)),
            'tau_ratio_achieved': float(rc_params.get('tau_ratio_achieved', 0)),
            'R_ma_was_capped': bool(rc_params.get('R_ma_was_capped', False)),
            
            # HVAC
            'Q_hvac_max': float(hvac_params['Q_hvac_max']),
            'Q_hvac_per_m2': float(hvac_params['Q_hvac_per_m2']),
            'hvac_estimation_method': str(hvac_params['method']),
            'hvac_correlation_r2': float(hvac_params.get('r2', 0.0)),
            'base_load_kw': float(hvac_params.get('base_load_kw', 0.0)),
            
            # Occupancy
            'occupancy_weekday': [float(x) for x in occupancy_patterns['weekday']],
            'occupancy_weekend': [float(x) for x in occupancy_patterns['weekend']],
            'peak_hour_weekday': int(occupancy_patterns['peak_hour_weekday']),
            'weekend_occupancy_ratio': float(occupancy_patterns['weekend_occupancy_ratio']),
            
            # Envelope
            'window_wall_ratio': float(wwr),
            
            # Climate context
            'climate_zone': str(climate_info['koppen']),
            'latitude': float(climate_info['latitude']),
            'hdd_annual': float(hdd),
            'cdd_annual': float(cdd),
            
            # Comfort bounds
            'T_comfort_min': 20.0,
            'T_comfort_max': 24.0,
            
            # Quality metrics
            'confidence_score': float(confidence_score),
            'data_duration_days': float((meter_data['timestamp'].max() - 
                                        meter_data['timestamp'].min()).days),
            'milp_ready': bool(confidence_score >= self.config.confidence_min_for_milp),
            
            # Estimation flags
            'estimation_flags': {
                'rc_params_validated': bool(rc_params.get('validated', True)),
                'hvac_capacity_typical': bool(hvac_params.get('is_typical', True)),
                'occupancy_pattern_normal': bool(occupancy_patterns.get('is_normal', True))
            },

            'g_sol': float(g_sol),  #  Effective solar aperture (mÃ‚Â²)
            'g_sol_per_m2': float(g_sol / square_meters),  # Useful for analysis
            
            # v2.3: Type-specific internal gains (used by optimizer)
            'internal_gain_wm2': float(internal_gain_wm2),
            'occupancy_heat_gain': float(occupancy_gain_per_person),
            'equipment_heat_gain': float(equipment_gain_wm2),
            'lighting_heat_gain': float(lighting_gain_wm2),
        }
        

        # --------------------------------------------------------------------
        # Final HVAC capacity calibration (MILP feasibility hardening)
        # --------------------------------------------------------------------
        template = self._calibrate_hvac_capacity(template)
        
        # ----------------------------------------------------------------
        # v3.0: HVAC oversizing noise (tightened from v2.3)
        # ----------------------------------------------------------------
        # Real-world HVAC systems are typically 10-50% oversized.
        # Refs: Djunaedy et al. (2011), Dominguez-Munoz et al. (2010)
        # Applied AFTER calibration so system always meets minimum demand,
        # but has variable headroom for pre-cooling.
        rng_hvac = np.random.RandomState(seed=int(building_id) + 4000)
        oversize_factor = rng_hvac.normal(
            HVAC_OVERSIZE_DISTRIBUTION['mean'],
            HVAC_OVERSIZE_DISTRIBUTION['std'],
        )
        oversize_factor = float(np.clip(
            oversize_factor,
            HVAC_OVERSIZE_DISTRIBUTION['min'],
            HVAC_OVERSIZE_DISTRIBUTION['max'],
        ))
        template['Q_hvac_max'] = float(template['Q_hvac_max'] * oversize_factor)
        template['Q_hvac_per_m2'] = float(
            template['Q_hvac_max'] / template['square_meters']
        )
        template['hvac_oversize_factor'] = float(oversize_factor)

        # ----------------------------------------------------------------
        # v3.2: Hard W/m² cap AFTER all sizing stages
        # ----------------------------------------------------------------
        # Calibration only increases Q_hvac_max (to ensure MILP feasibility),
        # and oversizing multiplies on top. For small buildings with low R_oa
        # (high conductance), calibration can push W/m² to 300-400+, far
        # beyond any realistic installed capacity.
        # This hard cap prevents that while preserving the calibration's
        # guarantee that the building can maintain comfort under design day.
        #
        # If the cap binds, it means the 2R2C model's R_oa implies a thermal
        # load that exceeds realistic HVAC sizing — the building will need to
        # rely on thermal mass to buffer peak loads, which is exactly the
        # regime we want for studying flexibility under constraints.
        HVAC_HARD_CAP_WM2 = {
            'Office': 150, 'Education': 130, 'Healthcare': 200,
            'Retail': 150, 'Lodging/residential': 120,
            'Entertainment/public assembly': 150,
            'Warehouse/storage': 60, 'Food sales and service': 200,
            'Public services': 150, 'Manufacturing/industrial': 120,
            'Parking': 50,
        }
        hard_cap_wm2 = HVAC_HARD_CAP_WM2.get(primary_use, 150)
        max_q_from_cap = hard_cap_wm2 * template['square_meters']
        if template['Q_hvac_max'] > max_q_from_cap:
            template['Q_hvac_max'] = float(max_q_from_cap)
            template['Q_hvac_per_m2'] = float(hard_cap_wm2)
            template['hvac_hard_capped'] = True
        else:
            template['hvac_hard_capped'] = False

        # Final safety pass
        template = self._to_native_types(template)

        return template
        

    def _calibrate_hvac_capacity(self, template: Dict) -> Dict:
        """
        Calibrate HVAC capacity using v3 full heat balance.
        """
        return calibrate_hvac_capacity(template, self.config, self.logger)
        

    def _estimate_floor_count(self, building_info: pd.Series, square_meters: float) -> int:
        """
        Estimate realistic floor count from building characteristics.
        
        ASHRAE floor_count data is unreliable - ~75% of buildings have missing data.
        Use building size and type to estimate when data is missing or suspicious.
        """
        primary_use = building_info.get('primary_use', 'Office')
        if pd.isna(primary_use):
            primary_use = 'Office'
        
        # Get reported floor count
        reported_floors = building_info.get('floor_count', np.nan)
        has_reported = not pd.isna(reported_floors) and reported_floors >= 1
        
        if has_reported:
            reported_floors = int(reported_floors)
        else:
            reported_floors = 1
        
        # Typical floor plate sizes by building type (mÃ‚Â²)
        typical_floor_sizes = {
            'Office': 2000,
            'Education': 2500,
            'Retail': 4000,
            'Warehouse/storage': 6000,
            'Healthcare': 2000,
            'Lodging/residential': 1500,
            'Public services': 2500,
            'Entertainment/public assembly': 3000,
            'default': 2500
        }
        
        typical_size = typical_floor_sizes.get(primary_use, typical_floor_sizes['default'])
        
        # Estimate floors from total area
        estimated_floors = max(1, int(np.ceil(square_meters / typical_size)))
        
        # Cap at reasonable limits by building type
        max_floors_by_type = {
            'Warehouse/storage': 2,
            'Retail': 4,
            'Education': 5,
            'Entertainment/public assembly': 3,
            'default': 15
        }
        
        max_floors = max_floors_by_type.get(primary_use, max_floors_by_type['default'])
        estimated_floors = min(estimated_floors, max_floors)
        
        # Decision logic:
        # - If reported data exists and seems reasonable, use it
        # - Otherwise use estimated
        if has_reported and 1 <= reported_floors <= max_floors:
            # Trust reported if it's within reasonable bounds
            return reported_floors
        else:
            # Use estimated
            return estimated_floors

    def _estimate_rc_parameters_v2(self, building_info: pd.Series, 
                                   climate_class: str,
                                   square_meters: float) -> Dict[str, float]:
        """
        2R2C thermal parameter estimation (v2.1 â€” corrected).

        Fixes vs v2.0
        --------------
        1. Envelope geometry now uses **footprint** area (= total / floors)
           for perimeter, roof, and ground-floor calculations.
        2. R_ma is derived from the target Ï„_mass **without** a hard clamp
           at 0.8 Ã— R_oa.  A soft sanity cap at 2 Ã— R_oa is applied only
           to prevent numerical instability in extreme edge-cases; for all
           realistic buildings R_ma < R_oa naturally.

        Model
        -----
        2R2C lumped-parameter network (ISO 13790, Â§12):

            T_out â”€â”€[R_oa]â”€â”€ T_air â”€â”€[R_ma]â”€â”€ T_mass
                              â”‚                  â”‚
                             C_air              C_mass
                              â”‚                  â”‚
                             GND               GND

        Time constants:
            Ï„_air  = R_oa Ã— C_air    (fast â€” air response to HVAC)
            Ï„_mass = R_ma Ã— C_mass   (slow â€” mass charging / discharging)

        For physically realistic dynamics: Ï„_mass â‰« Ï„_air.

        References
        ----------
        - ISO 13790:2008 Â§12  Energy performance of buildings
        - ASHRAE Handbook â€” Fundamentals, Ch. 18
        - Gouda et al. (2002) Building Thermal Model Reduction
        """
        
        year_built = building_info.get('year_built', 1980)
        if pd.isna(year_built):
            year_built = 1980
        year_built = int(year_built)
        
        primary_use = building_info.get('primary_use', 'Office')
        if pd.isna(primary_use):
            primary_use = 'Office'
        
        # Estimate floor count
        floor_count = self._estimate_floor_count(building_info, square_meters)
        
        # ========================================================================
        # STEP 1: Classify construction type
        # ========================================================================
        construction_class = self._classify_construction(year_built, primary_use, square_meters)
        
        # ========================================================================
        # STEP 2: Calculate thermal capacitances
        # ========================================================================
        
        floor_height = 3.5  # meters (typical commercial)
        
        # C_air: total building air volume (lumped single-zone model).
        # For N floors of height h and total area A:  V = A Ã— h
        air_volume = square_meters * floor_height  # mÂ³
        C_air = air_volume * 1.2 * 1005  # J/K  (ÏÂ·cp)
        
        # C_mass: effective thermal capacitance per mÂ² of TOTAL floor area.
        # Each floor contributes its own slab, partitions, etc., so using
        # total area (not footprint) is correct for a lumped model.
        #
        # Reference: ISO 13790:2008 Table 12 defines total internal heat
        # capacity per unit floor area for five classes:
        #   very_light:  80 kJ/(m2K)   light: 110 kJ/(m2K)
        #   medium:     165 kJ/(m2K)   heavy: 260 kJ/(m2K)
        #   very_heavy: 370 kJ/(m2K)
        #
        # For a 2R2C lumped single-zone model with hourly timestep, only
        # the first ~5-10 cm of exposed thermal mass participates in
        # sub-daily charge/discharge cycles (thermal penetration depth).
        # Effective mass fraction ~ 8-20% of ISO total, depending on
        # exposure and conductivity (Braun & Chaturvedi 2002;
        # Bacher & Madsen 2011; Gouda et al. 2002).
        #
        # Resulting effective values for 2R2C model:
        #   light:   110,000 x 0.08 =  8,000  J/(m2K)
        #   medium:  165,000 x 0.15 = 25,000  J/(m2K)
        #   heavy:   260,000 x 0.20 = 52,000  J/(m2K)
        #
        # v2.3: +/-15% within-class variation (seeded by building_id hash)
        #       to reflect real-world diversity in construction quality.
        mass_per_m2_base = {
            'light': 8_000,      # J/(mÂ²Â·K) - Wood/steel frame, light partitions
            'medium': 20_000,    # J/(mÂ²Â·K) - Steel frame with concrete floors
            'heavy': 50_000      # J/(mÂ²Â·K) - Concrete/masonry construction
        }[construction_class]
        
        # Building-specific noise (deterministic from building_info hash)
        bid = int(building_info.get('building_id', 0))
        rng = np.random.RandomState(seed=bid + 1000)
        mass_noise = rng.normal(1.0, 0.15)
        mass_noise = float(np.clip(mass_noise, 0.7, 1.3))
        mass_per_m2 = mass_per_m2_base * mass_noise
        
        C_mass = square_meters * mass_per_m2  # J/K
        
        # ========================================================================
        # STEP 3: Calculate envelope thermal resistance (R_oa)
        #                                          â˜… GEOMETRY FIX â˜…
        # ========================================================================
        
        u_value = self._estimate_u_value(year_built, climate_class)
        
        # â”€â”€ Footprint-based geometry â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        #
        # The building footprint is the ground-level plan area.
        # Perimeter, roof, and ground contact all scale with the footprint,
        # NOT with total floor area.
        #
        #   footprint = total_area / floor_count
        #   perimeter ~ 4 * sqrt(footprint)         (square plan assumption)
        #   wall_area = perimeter * floors * floor_height
        #   roof_area = footprint               (top floor only)
        #   ground_area = footprint             (single-storey only)
        #
        footprint = square_meters / max(floor_count, 1)
        
        perimeter = 4.0 * np.sqrt(footprint)
        wall_area = perimeter * floor_count * floor_height
        roof_area = footprint
        floor_area_ground = footprint if floor_count == 1 else 0.0
        
        envelope_area = wall_area + roof_area + floor_area_ground
        
        # Thermal conductance  H_tr = U * A_env   (W/K)
        H_tr = u_value * envelope_area
        
        # R_oa from physics
        R_oa_physics = 1.0 / H_tr
        
        # Target tau_air based on building characteristics
        tau_air_target = self._get_target_tau_air(construction_class, square_meters)
        
        # R_oa from target time constant: tau_air = R_oa * C_air
        R_oa_target = (tau_air_target * 3600) / C_air
        
        # Blend physics and empirical (favor empirical for stability)
        alpha_blend = 0.3  # 30% physics, 70% empirical
        R_oa = alpha_blend * R_oa_physics + (1 - alpha_blend) * R_oa_target
        
        # v2.3: Add ±20% envelope quality noise (building-specific, deterministic)
        #       Reflects variation in insulation quality, air tightness, etc.
        rng_env = np.random.RandomState(seed=bid + 2000)
        envelope_noise = rng_env.normal(1.0, 0.20)
        envelope_noise = float(np.clip(envelope_noise, 0.6, 1.5))
        R_oa = R_oa * envelope_noise
        
        # Safety clamp
        R_oa = float(np.clip(R_oa, 0.0001, 0.02))  # K/W
        
        # ========================================================================
        # STEP 4: Calculate internal thermal resistance (R_ma)
        #                                          â˜… CLAMP FIX â˜…
        # ========================================================================
        #
        # v2.0 bug:  R_ma = min(R_ma, 0.8 * R_oa)
        # This forced tau_mass/tau_air = 0.8 * C_mass/C_air for EVERY building,
        # eliminating the variability needed for flexibility analysis.
        #
        # Physics:  R_ma represents heat transfer between the air node and
        # the thermal mass (convection from slab surfaces + conduction into
        # the slab).  There is no fundamental requirement that R_ma < R_oa.
        # In a heavily insulated building (high R_oa) with a thick exposed
        # concrete core (moderate R_ma), R_ma > R_oa is entirely physical.
        #
        # New approach:
        #   1. Compute R_ma from target tau_mass (= multiplier * tau_air).
        #   2. Apply a SOFT upper bound at 2 * R_oa to avoid extreme cases
        #      where mass is nearly decoupled from air (numerically stiff).
        #   3. Log if the soft cap binds -- helps diagnose edge cases without
        #      silently destroying variability.
        
        tau_mass_multiplier = {
            'light': 4.0,
            'medium': 6.0,
            'heavy': 7.0       # v2.3: reduced from 10 → 7 (literature: 15-50h typical)
        }[construction_class]
        
        # Calculate actual tau_air
        tau_air = R_oa * C_air / 3600  # hours
        
        # Target tau_mass
        tau_mass_target = tau_air * tau_mass_multiplier
        
        # Calculate R_ma to achieve target tau_mass
        # tau_mass = R_ma * C_mass  ->  R_ma = tau_mass * 3600 / C_mass
        R_ma_target = (tau_mass_target * 3600) / C_mass
        
        # Soft sanity cap: R_ma up to 2 * R_oa (generous, not 0.8 * R_oa)
        # Only clips truly extreme edge-cases
        R_ma_cap = R_oa * 2.0
        R_ma_was_capped = bool(R_ma_target > R_ma_cap)
        R_ma = min(R_ma_target, R_ma_cap)
        
        if R_ma_was_capped:
            self.logger.debug(
                f"R_ma soft-capped: target {R_ma_target:.8f} -> "
                f"cap {R_ma_cap:.8f} K/W  (2*R_oa)"
            )
        
        # Hard floor: R_ma must be positive
        R_ma = float(np.clip(R_ma, 1e-6, None))
        
        # ========================================================================
        # STEP 5: Calculate actual time constants
        # ========================================================================
        
        tau_air = R_oa * C_air / 3600  # hours
        tau_mass = R_ma * C_mass / 3600  # hours
        
        # ========================================================================
        # STEP 6: Validate
        # ========================================================================
        
        validated = True
        if self.config.rc_validation_enabled:
            tau_air_ok = self.config.tau_air_range[0] <= tau_air <= self.config.tau_air_range[1]
            tau_mass_ok = self.config.tau_mass_range[0] <= tau_mass <= self.config.tau_mass_range[1]
            tau_ordering_ok = tau_mass > tau_air
            
            validated = tau_air_ok and tau_mass_ok and tau_ordering_ok
            
            if not validated:
                self.logger.debug(
                    f"RC validation: tau_air={tau_air:.1f}h  tau_mass={tau_mass:.1f}h  "
                    f"ratio={tau_mass/max(tau_air, 1e-9):.1f}  "
                    f"air_ok={tau_air_ok}  mass_ok={tau_mass_ok}  order_ok={tau_ordering_ok}"
                )
        
        return {
            # -- Core parameters (unchanged keys) -------------------------
            'C_m': float(C_mass),
            'C_a': float(C_air),
            'R_oa': float(R_oa),
            'R_ma': float(R_ma),
            'tau_air_hours': float(tau_air),
            'tau_mass_hours': float(tau_mass),
            'construction_class': construction_class,
            'u_value_estimate': float(u_value),
            'validated': validated,
            # -- Diagnostics (superset of original) -----------------------
            'H_tr': float(H_tr),
            'envelope_area': float(envelope_area),
            'mass_per_m2': float(mass_per_m2),
            'tau_mass_multiplier': float(tau_mass_multiplier),
            'floor_count_estimated': int(floor_count),
            # -- New diagnostics ------------------------------------------
            'footprint_area': float(footprint),
            'wall_area': float(wall_area),
            'roof_area': float(roof_area),
            'R_oa_physics': float(R_oa_physics),
            'R_oa_target': float(R_oa_target),
            'R_ma_target': float(R_ma_target),
            'R_ma_was_capped': bool(R_ma_was_capped),
            'tau_mass_target': float(tau_mass_target),
            'tau_ratio_achieved': float(tau_mass / max(tau_air, 1e-9)),
        }


    def _get_target_tau_air(self, construction_class: str, square_meters: float) -> float:
        """
        Get target air time constant based on construction class and size.
        
        Ãâ€ž_air represents how quickly the indoor air temperature responds to 
        HVAC input and outdoor conditions.
        
        Typical values from building energy simulation:
        - Small light buildings: 1-3 hours
        - Medium commercial: 3-8 hours  
        - Large heavy buildings: 8-20 hours
        """
        # Base values by construction type
        base_tau = {
            'light': 2.0,
            'medium': 5.0,
            'heavy': 10.0
        }[construction_class]
        
        # Size scaling: larger buildings have more thermal inertia
        # Use logarithmic scaling to avoid extreme values
        reference_area = 2000.0  # mÃ‚Â² (typical medium building)
        size_factor = 1.0 + 0.3 * np.log10(max(square_meters, 100) / reference_area)
        
        # Clamp size factor
        size_factor = np.clip(size_factor, 0.5, 2.0)
        
        return base_tau * size_factor

    def _classify_construction(self, year_built: int, primary_use: str,
                               square_meters: float = 5000.0) -> str:
        """
        Classify construction by thermal mass based on building type, era, AND size.
        
        v3.0 enhancement: Building size now influences classification.
        Small buildings (<1,500 m²) are predominantly light/medium construction
        regardless of use — metal buildings, wood frame, light steel.
        This aligns with CBECS wall-type data showing steel frame and wood
        dominate in smaller commercial buildings.
        
        References:
            - CBECS 2018, Table B6: Wall construction material by building size
            - ASHRAE 90.1 Appendix A: Construction assembly defaults
            - DOE Reference Building prototypes (small vs large office)
        """
        # ── Small buildings (<1,000 m² / ~10,750 sqft) ──────────────────
        # Predominantly light construction: metal frame, wood, light steel
        # CBECS: buildings <5,000 sqft are 60%+ wood/metal frame
        if square_meters < 1000:
            if primary_use in ['Healthcare']:
                return 'medium'  # Even small clinics use concrete block
            return 'light'
        
        # ── Small-medium buildings (1,000-2,500 m² / 10,750-27,000 sqft) ──
        if square_meters < 2500:
            if primary_use in ['Warehouse/storage', 'Parking']:
                return 'light'
            if primary_use in ['Healthcare']:
                return 'medium'
            if primary_use in ['Education', 'Public services']:
                return 'heavy' if year_built < 1980 else 'medium'
            if primary_use in ['Retail', 'Food sales and service']:
                return 'light'
            # Office, lodging, entertainment
            return 'light' if year_built >= 2000 else 'medium'
        
        # ── Medium buildings (2,500-10,000 m² / 27,000-107,600 sqft) ────
        if square_meters < 10000:
            if primary_use in ['Warehouse/storage', 'Parking']:
                return 'light'
            if primary_use in ['Healthcare']:
                return 'heavy'
            if primary_use in ['Education', 'Public services']:
                return 'heavy' if year_built < 1980 else 'medium'
            if primary_use in ['Retail', 'Food sales and service',
                               'Entertainment/public assembly']:
                return 'light' if year_built >= 1990 else 'medium'
            # Office, lodging
            return 'medium'
        
        # ── Large buildings (>10,000 m² / >107,600 sqft) ────────────────
        # Typically concrete/steel frame with concrete floors
        if primary_use in ['Warehouse/storage']:
            return 'medium'  # Large warehouses: tilt-up concrete
        if primary_use in ['Healthcare', 'Education', 'Public services']:
            return 'heavy'
        if primary_use in ['Retail', 'Entertainment/public assembly']:
            return 'medium'  # Large retail: steel + concrete deck
        if year_built < 1970:
            return 'heavy'   # Pre-1970 large buildings: masonry/concrete
        return 'medium'      # Modern large: steel frame + concrete floors

    def _estimate_u_value(self, year_built: int, climate_class: str) -> float:
        """Estimate envelope U-value (W/(mÃ‚Â²Ã‚Â·K)) based on era and climate"""
        # Climate adjustment
        climate_factor = {
            'hot': 1.2,    # Less insulation needed
            'mixed': 1.0,
            'cold': 0.8    # More insulation required
        }.get(climate_class, 1.0)
        
        # Era-based U-values (based on building codes)
        if year_built < 1980:
            base_u = 2.0
        elif year_built < 2000:
            base_u = 1.2
        elif year_built < 2010:
            base_u = 0.7
        else:
            base_u = 0.5
        
        return base_u * climate_factor

    def _estimate_hvac_capacity_v2(self, building_info: pd.Series, 
                                   meter_data: pd.DataFrame,
                                   weather_data: pd.DataFrame) -> Dict[str, float]:
        """Enhanced HVAC capacity estimation using weather correlation."""
        square_meters = building_info.get('square_meters', 1000)
        if pd.isna(square_meters):
            square_meters = 1000
        
        primary_use = building_info.get('primary_use', 'Office')
        if pd.isna(primary_use):
            primary_use = 'Office'
        
        try:
            result = self._hvac_weather_correlation(
                meter_data, weather_data, square_meters, primary_use
            )
            
            if result['r2'] >= self.config.hvac_correlation_threshold:
                return result
            else:
                self.logger.debug(
                    f"Building: Low weather correlation RÃ‚Â²={result['r2']:.3f}, using fallback"
                )
        except Exception as e:
            self.logger.debug(f"Weather correlation failed: {e}")
        
        return self._hvac_peak_load_method(meter_data, square_meters, primary_use)

    def _hvac_weather_correlation(self, meter_data: pd.DataFrame,
                                  weather_data: pd.DataFrame,
                                  square_meters: float,
                                  primary_use: str) -> Dict[str, float]:
        """Estimate HVAC capacity using weather correlation"""
        df = meter_data.merge(
            weather_data[['timestamp', 'air_temperature']], 
            on='timestamp', 
            how='inner'
        )
        
        if len(df) < 100:
            raise ValueError("Insufficient overlapping data")
        
        df = df.sort_values('timestamp')
        df['hour'] = df['timestamp'].dt.hour
        df['is_night'] = df['hour'].between(2, 5)
        df['is_weekend'] = df['timestamp'].dt.dayofweek >= 5
        
        base_load_kw = df[df['is_night'] & df['is_weekend']]['meter_reading'].quantile(0.25)
        df['load_above_base'] = np.maximum(0, df['meter_reading'] - base_load_kw)
        
        df['cdh'] = np.maximum(0, df['air_temperature'] - 18.0)
        df['hdh'] = np.maximum(0, 15.0 - df['air_temperature'])
        
        from sklearn.linear_model import LinearRegression
        X = df[['cdh', 'hdh']].values
        y = df['load_above_base'].values
        
        reg = LinearRegression().fit(X, y)
        r2 = reg.score(X, y)
        
        df['hvac_load_estimate'] = reg.predict(X)
        peak_hvac_kw = df['hvac_load_estimate'].quantile(0.95)
        
        Q_hvac_max_kw = peak_hvac_kw * (1 + self.config.hvac_safety_margin_pct / 100)
        Q_hvac_max_w = Q_hvac_max_kw * 1000
        hvac_w_per_m2 = Q_hvac_max_w / square_meters
        
        is_typical = self._validate_hvac_capacity(hvac_w_per_m2, primary_use)
        
        if not is_typical:
            hvac_w_per_m2 = self._get_typical_hvac_capacity(primary_use, square_meters)
            Q_hvac_max_w = hvac_w_per_m2 * square_meters
        
        return {
            'Q_hvac_max': Q_hvac_max_w,
            'Q_hvac_per_m2': hvac_w_per_m2,
            'base_load_kw': base_load_kw,
            'r2': r2,
            'method': 'weather_correlation',
            'is_typical': is_typical
        }

    def _hvac_peak_load_method(self, meter_data: pd.DataFrame,
                               square_meters: float,
                               primary_use: str) -> Dict[str, float]:
        """Fallback: Simple peak load method"""
        peak_kw = meter_data['meter_reading'].quantile(0.95)
        
        hvac_kw = peak_kw * 0.6
        Q_hvac_max_w = hvac_kw * 1000
        hvac_w_per_m2 = Q_hvac_max_w / square_meters
        
        is_typical = self._validate_hvac_capacity(hvac_w_per_m2, primary_use)
        
        if not is_typical:
            hvac_w_per_m2 = self._get_typical_hvac_capacity(primary_use, square_meters)
            Q_hvac_max_w = hvac_w_per_m2 * square_meters
        
        return {
            'Q_hvac_max': Q_hvac_max_w,
            'Q_hvac_per_m2': hvac_w_per_m2,
            'base_load_kw': 0.0,
            'r2': 0.0,
            'method': 'peak_load',
            'is_typical': is_typical
        }

    def _validate_hvac_capacity(self, hvac_w_per_m2: float, primary_use: str) -> bool:
        """
        Check if HVAC capacity is within standards-aligned range.
        
        v3.0: Uses HVAC_CAPACITY_RANGES_WM2 module constant (ASHRAE/DOE benchmarks).
        """
        min_typical, max_typical = HVAC_CAPACITY_RANGES_WM2.get(
            primary_use, HVAC_CAPACITY_RANGES_WM2.get('Other', (40, 130))
        )
        return min_typical <= hvac_w_per_m2 <= max_typical

    def _get_typical_hvac_capacity(self, primary_use: str,
                                    square_meters: float = 5000.0) -> float:
        """
        Get typical HVAC capacity for building type and size.
        
        v3.1: Reduced base values to align with DOE Reference Buildings.
        Size-dependent scaling retained but small-building multiplier
        reduced from 1.15 to 1.05 to prevent excessive headroom.
        
        References:
            - DOE Reference Buildings: Small Office ~77 W/m², Medium ~85, Large ~68
            - ASHRAE Handbook—HVAC Applications, sizing guidelines
        """
        # Base capacity at reference size (5,000 m²)
        # v3.1: Reduced ~10-15% from v3.0 to match DOE autosize outputs
        base_capacity = {
            'Office':                        80,    # was 85; DOE med=85, large=68
            'Education':                     65,    # was 70; DOE primary=92, secondary=79
            'Healthcare':                   110,    # was 120; DOE hospital=134
            'Warehouse/storage':             25,    # was 35; DOE=22
            'Retail':                        70,    # was 80; DOE=73
            'Lodging/residential':           55,    # was 60; DOE small=63, large=71
            'Public services':               70,    # was 80
            'Entertainment/public assembly': 80,    # was 90
            'Food sales and service':       110,    # was 130
            'Parking':                       20,    # was 25
            'Manufacturing/industrial':      50,    # was 60
        }
        base = base_capacity.get(primary_use, 70)
        
        # Size scaling factor:
        # v3.1: Reduced small-building multiplier from 1.15 to 1.05
        # v3.2: Reduced large-building multiplier from 0.80 to 0.65
        # Large buildings (>10,000 m²) at 0.80× still have enormous absolute
        # Q_max that never binds during peak. At 0.65× a 10,000 m² office
        # gets 80×0.65=52 W/m² → 520 kW, which is closer to steady-state
        # hot_summer load (~350 kW) → utilization ~67%.
        if square_meters < 1000:
            scale = 1.05
        elif square_meters < 3000:
            scale = 1.0
        elif square_meters < 10000:
            scale = 0.85
        else:
            scale = 0.65
        
        return base * scale

    def _extract_occupancy_patterns_v2(self, meter_df: pd.DataFrame,
                                       primary_use: str) -> Dict:
        """Enhanced occupancy pattern extraction"""
        meter_df = meter_df.copy()
        meter_df['hour'] = meter_df['timestamp'].dt.hour
        meter_df['dayofweek'] = meter_df['timestamp'].dt.dayofweek
        meter_df['is_weekend'] = meter_df['dayofweek'].isin([5, 6])
        
        base = meter_df[meter_df['hour'].between(2, 5)]['meter_reading'].quantile(0.1)
        meter_df['load_above_base'] = np.maximum(0, meter_df['meter_reading'] - base)
        
        weekday_data = (
            meter_df[~meter_df['is_weekend']]
            .groupby('hour')['load_above_base']
            .mean()
        )
        
        weekday_smooth = weekday_data.rolling(window=3, center=True, min_periods=1).mean()
        weekday_norm = (weekday_smooth / (weekday_smooth.max() + 1e-6)).fillna(0).clip(0, 1)
        
        weekend_data = (
            meter_df[meter_df['is_weekend']]
            .groupby('hour')['load_above_base']
            .mean()
        )
        weekend_smooth = weekend_data.rolling(window=3, center=True, min_periods=1).mean()
        weekend_norm = (weekend_smooth / (weekend_smooth.max() + 1e-6)).fillna(0).clip(0, 1)
        
        is_normal = True
        peak_hour = int(weekday_norm.idxmax()) if weekday_norm.max() > 0 else 12
        weekend_ratio = weekend_norm.mean() / (weekday_norm.mean() + 1e-6)
        
        return {
            'weekday': weekday_norm.values,
            'weekend': weekend_norm.values,
            'peak_hour_weekday': peak_hour,
            'weekend_occupancy_ratio': float(weekend_ratio),
            'is_normal': is_normal
        }

    def _estimate_window_wall_ratio(self, building_info: pd.Series) -> float:
        """Estimate WWR based on building type and era"""
        primary_use = building_info.get('primary_use', 'Office')
        year_built = building_info.get('year_built', 1980)
        
        if pd.isna(primary_use):
            primary_use = 'Office'
        if pd.isna(year_built):
            year_built = 1980
        
        wwr_by_type = {
            'Office': {'pre_1980': 0.35, '1980_2000': 0.40, 'post_2000': 0.45},
            'Retail': {'pre_1980': 0.20, '1980_2000': 0.25, 'post_2000': 0.30},
            'Warehouse/storage': {'pre_1980': 0.10, '1980_2000': 0.10, 'post_2000': 0.15},
            'Education': {'pre_1980': 0.30, '1980_2000': 0.35, 'post_2000': 0.40}
        }
        
        era = 'pre_1980' if year_built < 1980 else ('1980_2000' if year_built < 2000 else 'post_2000')
        default = {'pre_1980': 0.25, '1980_2000': 0.30, 'post_2000': 0.35}
        
        return wwr_by_type.get(primary_use, default)[era]

    def _calculate_hdd_cdd_bins(self, weather_data: pd.DataFrame) -> Tuple[float, float]:
        """Calculate annual heating and cooling degree days"""
        if 'air_temperature' not in weather_data.columns:
            return 0.0, 0.0
        
        temps = weather_data['air_temperature'].dropna()
        
        hdd = np.maximum(0, 18.0 - temps).sum()
        cdd = np.maximum(0, temps - 18.0).sum()
        
        return float(hdd), float(cdd)

    def _categorize_building(self, square_meters: float, primary_use: str) -> str:
        """Categorize building for clustering"""
        if square_meters < 2000:
            size = "small"
        elif square_meters < 10000:
            size = "medium"
        else:
            size = "large"
        
        use_map = {
            'Office': 'office',
            'Education': 'education',
            'Lodging/residential': 'residential',
            'Public services': 'public',
            'Entertainment/public assembly': 'assembly',
            'Retail': 'retail',
            'Warehouse/storage': 'warehouse',
            'Food sales and service': 'retail',
            'Religious worship': 'assembly',
            'Healthcare': 'healthcare',
            'Parking': 'warehouse',
            'Manufacturing/industrial': 'warehouse',
            'Services': 'office',
            'Technology/science': 'office',
            'Utility': 'warehouse',
            'Other': 'other'
        }
        
        use_category = use_map.get(primary_use, 'other')
        return f"{size}_{use_category}"

    def _calculate_confidence_score(self, building_info: pd.Series,
                                    meter_data: pd.DataFrame,
                                    weather_data: pd.DataFrame,
                                    rc_params: Dict,
                                    hvac_params: Dict) -> float:
        """Calculate confidence score for building template (0.0 - 1.0)."""
        score = 0.0
        
        # Factor 1: Metadata completeness (0-0.25)
        metadata_fields = ['square_feet', 'floor_count', 'year_built', 'primary_use']
        complete_fields = sum(1 for f in metadata_fields if not pd.isna(building_info.get(f)))
        score += 0.25 * (complete_fields / len(metadata_fields))
        
        # Factor 2: RC parameters validated (0-0.25)
        if rc_params.get('validated', False):
            score += 0.25
        else:
            score += 0.10
        
        # Factor 3: HVAC estimation quality (0-0.30)
        if hvac_params['method'] == 'weather_correlation':
            r2 = hvac_params.get('r2', 0)
            score += 0.30 * min(1.0, r2 / 0.6)
        elif hvac_params['method'] == 'peak_load':
            score += 0.15
        
        if hvac_params.get('is_typical', False):
            score += 0.05
        
        # Factor 4: Data duration (0-0.20)
        duration_days = (meter_data['timestamp'].max() - meter_data['timestamp'].min()).days
        duration_score = min(1.0, duration_days / 365)
        score += 0.20 * duration_score
        
        return min(1.0, score)

    def run_full_pipeline(self) -> Dict:
        """Run complete preprocessing pipeline."""
        self.logger.info("=" * 70)
        self.logger.info(f"ASHRAE GEPIII Preprocessing Pipeline v{PREPROCESSOR_VERSION}")
        self.logger.info("=" * 70)
        
        start_time = datetime.now()
        
        # Step 1: Load raw data
        buildings_df, weather_df, meter_df = self.load_raw_data()
        
        # Step 2: Clean weather data
        cleaned_weather = self.clean_weather_data(weather_df)
        self.logger.info(f"Ã¢Å“â€œ Cleaned weather for {len(cleaned_weather)} sites")
        
        # Step 3: Clean meter data
        cleaned_meters = self.clean_meter_data(meter_df, buildings_df)
        self.logger.info(f"Ã¢Å“â€œ Cleaned meter data for {len(cleaned_meters)} buildings")
        
        # Step 4: Generate building templates
        approved_buildings = self.generate_building_templates(
            buildings_df, cleaned_meters, cleaned_weather
        )
        self.logger.info(f"Ã¢Å“â€œ Generated {len(approved_buildings)} building templates")
        
        # Step 5: Create approved buildings list
        self.logger.info("Creating approved buildings list...")
        approved_df = pd.DataFrame(approved_buildings)
        approved_df.to_csv(self.approved_dir / "approved_buildings.csv", index=False)
        
        with open(self.approved_dir / "approved_buildings.yaml", 'w') as f:
            yaml.dump(
                [dict(row) for _, row in approved_df.iterrows()], 
                f, 
                default_flow_style=False
            )
        
        # Step 6: Generate summary report
        summary = self._generate_summary_report(
            approved_df, cleaned_weather, start_time
        )
        
        self.logger.info("=" * 70)
        self.logger.info("Ã¢Å“â€œ Preprocessing Complete!")
        self.logger.info(f"  Output: {self.output_root}")
        self.logger.info(f"  Buildings: {len(approved_buildings)}")
        self.logger.info(f"  MILP-ready: {approved_df['milp_ready'].sum()}")
        self.logger.info(f"  Avg confidence: {approved_df['confidence_score'].mean():.2f}")
        self.logger.info(f"  Duration: {datetime.now() - start_time}")
        self.logger.info("=" * 70)
        
        return summary

    def _generate_summary_report(self, approved_df: pd.DataFrame,
                                 cleaned_weather: Dict,
                                 start_time: datetime) -> Dict:
        """Generate comprehensive summary report"""
        
        report = {
            'preprocessing_metadata': {
                'version': PREPROCESSOR_VERSION,
                'timestamp': datetime.now().isoformat(),
                'duration_seconds': (datetime.now() - start_time).total_seconds(),
                'resume_mode': self.resume
            },
            'configuration': asdict(self.config),
            'statistics': {
                'total_buildings': len(approved_df),
                'milp_ready_buildings': int(approved_df['milp_ready'].sum()),
                'total_sites': len(cleaned_weather),
                'building_categories': approved_df['building_category'].value_counts().to_dict(),
                'primary_uses': approved_df['primary_use'].value_counts().to_dict(),
                'construction_classes': approved_df['construction_class'].value_counts().to_dict(),
                'hvac_estimation_methods': approved_df['hvac_estimation_method'].value_counts().to_dict(),
            },
            'quality_metrics': {
                'avg_confidence_score': float(approved_df['confidence_score'].mean()),
                'min_confidence_score': float(approved_df['confidence_score'].min()),
                'max_confidence_score': float(approved_df['confidence_score'].max()),
                'high_confidence_count': int((approved_df['confidence_score'] >= 0.7).sum()),
                'low_confidence_count': int((approved_df['confidence_score'] < 0.5).sum()),
            },
            'rc_parameters': {
                'tau_air_hours': {
                    'min': float(approved_df['tau_air_hours'].min()),
                    'max': float(approved_df['tau_air_hours'].max()),
                    'mean': float(approved_df['tau_air_hours'].mean()),
                    'median': float(approved_df['tau_air_hours'].median())
                },
                'tau_mass_hours': {
                    'min': float(approved_df['tau_mass_hours'].min()),
                    'max': float(approved_df['tau_mass_hours'].max()),
                    'mean': float(approved_df['tau_mass_hours'].mean()),
                    'median': float(approved_df['tau_mass_hours'].median())
                }
            },
            'building_characteristics': {
                'square_meters': {
                    'min': float(approved_df['square_meters'].min()),
                    'max': float(approved_df['square_meters'].max()),
                    'mean': float(approved_df['square_meters'].mean()),
                    'median': float(approved_df['square_meters'].median())
                },
                'hvac_capacity_per_m2': {
                    'min': float(approved_df['Q_hvac_per_m2'].min()),
                    'max': float(approved_df['Q_hvac_per_m2'].max()),
                    'mean': float(approved_df['Q_hvac_per_m2'].mean()),
                    'median': float(approved_df['Q_hvac_per_m2'].median())
                },
                'data_duration_days': {
                    'min': float(approved_df['data_duration_days'].min()),
                    'max': float(approved_df['data_duration_days'].max()),
                    'mean': float(approved_df['data_duration_days'].mean())
                }
            }
        }
        
        report_path = self.approved_dir / "preprocessing_report.yaml"
        with open(report_path, 'w') as f:
            yaml.dump(report, f, default_flow_style=False, sort_keys=False)
        
        self.logger.info(f"Generated summary report: {report_path}")
        
        return report