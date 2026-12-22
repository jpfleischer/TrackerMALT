import os
import re
from typing import Optional

_HIV_RE = re.compile(r"hiv(\d+)", re.IGNORECASE)
H_TAG_DEFAULT = os.getenv("H_TAG", "cam_to_map")
H_TAG_SHIFTED = os.getenv("H_TAG_SHIFTED", "cam_to_map_shifted")

def parse_hiv_number(video_key: str) -> Optional[int]:
    m = _HIV_RE.search(video_key)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def calibration_tag(video_key: str, requested_approach: Optional[str], intersection_id: Optional[str] = None,
                    previous_calibration=None) -> str:
    if isinstance(previous_calibration, dict):
        selected = previous_calibration.get("selected_tag") or previous_calibration.get("tag")
        if selected:
            return selected
    # These intersection 6 recordings share the verified alternate camera view.
    n = parse_hiv_number(video_key)
    if (intersection_id == "6" and requested_approach == "East_Bound" and n is not None
            and (90 <= n <= 100 or 420 <= n <= 422 or 428 <= n <= 431)):
        return H_TAG_SHIFTED
    if not requested_approach and n is not None and 415 <= n <= 427:
        return H_TAG_SHIFTED
    return H_TAG_DEFAULT

