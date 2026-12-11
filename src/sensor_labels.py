"""Verified display labels for the Kaggle Pump Sensor Data channels.

The keys remain the model's original feature names. Use labels only for UI
presentation; never rename/reorder columns passed to the fitted estimator.
Descriptions are from IBM's Pump Data Dictionary. sensor_15, sensor_36 and
sensor_49 are intentionally marked unknown/undocumented.
"""
from __future__ import annotations

SENSOR_LABELS: dict[str, str] = {
    "sensor_00": "Motor Casing Vibration",
    "sensor_01": "Motor Frequency A",
    "sensor_02": "Motor Frequency B",
    "sensor_03": "Motor Frequency C",
    "sensor_04": "Motor Speed",
    "sensor_05": "Motor Current",
    "sensor_06": "Motor Active Power",
    "sensor_07": "Motor Apparent Power",
    "sensor_08": "Motor Reactive Power",
    "sensor_09": "Motor Shaft Power",
    "sensor_10": "Motor Phase Current A",
    "sensor_11": "Motor Phase Current B",
    "sensor_12": "Motor Phase Current C",
    "sensor_13": "Motor Coupling Vibration",
    "sensor_14": "Motor Phase Voltage AB",
    "sensor_15": "Sensor 15 (undocumented)",
    "sensor_16": "Motor Phase Voltage BC",
    "sensor_17": "Motor Phase Voltage CA",
    "sensor_18": "Pump Casing Vibration",
    "sensor_19": "Pump Stage 1 Impeller Speed",
    "sensor_20": "Pump Stage 1 Impeller Speed",
    "sensor_21": "Pump Stage 1 Impeller Speed",
    "sensor_22": "Pump Stage 1 Impeller Speed",
    "sensor_23": "Pump Stage 1 Impeller Speed",
    "sensor_24": "Pump Stage 1 Impeller Speed",
    "sensor_25": "Pump Stage 2 Impeller Speed",
    "sensor_26": "Pump Stage 2 Impeller Speed",
    "sensor_27": "Pump Stage 2 Impeller Speed",
    "sensor_28": "Pump Stage 2 Impeller Speed",
    "sensor_29": "Pump Stage 2 Impeller Speed",
    "sensor_30": "Pump Stage 2 Impeller Speed",
    "sensor_31": "Pump Stage 2 Impeller Speed",
    "sensor_32": "Pump Stage 2 Impeller Speed",
    "sensor_33": "Pump Stage 2 Impeller Speed",
    "sensor_34": "Pump Inlet Flow",
    "sensor_35": "Pump Discharge Flow",
    "sensor_36": "Pump (measurement unknown)",
    "sensor_37": "Pump Lube Oil Overhead Reservoir Level",
    "sensor_38": "Pump Lube Oil Return Temperature",
    "sensor_39": "Pump Lube Oil Supply Temperature",
    "sensor_40": "Pump Thrust Bearing Active Temperature",
    "sensor_41": "Motor Non-Drive-End Radial Bearing Temperature 1",
    "sensor_42": "Motor Non-Drive-End Radial Bearing Temperature 2",
    "sensor_43": "Pump Thrust Bearing Inactive Temperature",
    "sensor_44": "Pump Drive-End Radial Bearing Temperature 1",
    "sensor_45": "Pump Non-Drive-End Radial Bearing Temperature 1",
    "sensor_46": "Pump Non-Drive-End Radial Bearing Temperature 2",
    "sensor_47": "Pump Drive-End Radial Bearing Temperature 2",
    "sensor_48": "Pump Inlet Pressure",
    "sensor_49": "Pump (temperature measurement unknown)",
    "sensor_50": "Pump Discharge Pressure 1",
    "sensor_51": "Pump Discharge Pressure 2",
}

def sensor_label(feature_name: str) -> str:
    """Return a human-readable label while preserving unknown feature names."""
    key = str(feature_name).strip().lower()
    return SENSOR_LABELS.get(key, key)

def sensor_label_with_id(feature_name: str) -> str:
    """Label suitable for a form: physical meaning plus original feature ID."""
    key = str(feature_name).strip().lower()
    label = sensor_label(key)
    return f"{label}  ({key})"

def label_features(feature_names):
    """Return labels in exactly the same order as feature_names."""
    return [sensor_label_with_id(name) for name in feature_names]
