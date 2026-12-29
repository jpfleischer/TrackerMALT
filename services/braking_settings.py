import math
import os

DEFAULT_ACCEL_G = 0.225


def validate_settings(accel_g, speed_drop):
    values = {"accel_g": float(accel_g), "speed_drop": float(speed_drop)}
    for key, maximum in (("accel_g", 2.0), ("speed_drop", 30.0)):
        if not math.isfinite(values[key]) or not 0 < values[key] <= maximum:
            raise ValueError(f"{key} must be greater than zero and at most {maximum}")
    return values


def default_settings():
    return validate_settings(os.getenv("BRAKING_ACCEL_TRIGGER_G", str(DEFAULT_ACCEL_G)),
                             os.getenv("BRAKING_MIN_DELTA_V", "0.6"))
