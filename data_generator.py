import numpy as np
import pandas as pd


def generate_telemetry(days: int = 14, fault: str = "None", seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(end=pd.Timestamp.now().floor("h"), periods=days * 24, freq="h")
    n = len(timestamps)

    # Simulate office hours demand curve (peaks at 10 AM and 4 PM)
    hours = timestamps.hour
    office_factor = np.where((hours >= 9) & (hours <= 18), 1.0, 0.1)
    cups = rng.poisson(lam=18 * office_factor)

    boiler_temp = 93.0 + rng.normal(0, 0.4, n)        # °C
    pump_pressure = 9.0 + rng.normal(0, 0.2, n)       # bar
    grind_time = 6.2 + rng.normal(0, 0.15, n)         # seconds
    boiler_current = 10.5 + rng.normal(0, 0.25, n)    # amps

    # Inject gradual drift in the final 48 hours to mimic early failure
    drift_idx = np.arange(n - 48, n)
    ramp = np.linspace(0, 1, 48)

    if fault == "Boiler Scale Buildup":
        boiler_current[drift_idx] += ramp * 2.8
        boiler_temp[drift_idx] += rng.normal(0, 1.4, 48) * ramp
    elif fault == "Pump Seal Leak":
        pump_pressure[drift_idx] -= ramp * 2.6
    elif fault == "Grinder Burr Wear":
        grind_time[drift_idx] += ramp * 2.9

    return pd.DataFrame({
        "timestamp": timestamps,
        "cups_dispensed": cups,
        "boiler_temp_c": np.round(boiler_temp, 2),
        "pump_pressure_bar": np.round(pump_pressure, 2),
        "grind_time_s": np.round(grind_time, 2),
        "boiler_current_a": np.round(boiler_current, 2),
    })
