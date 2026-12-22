"""Geometry checks shared by API saves and worker braking analysis."""
from math import hypot, isfinite


def divider_side_sign(stopbar_center, divider_p1, divider_p2):
    if not all(isfinite(v) for p in (stopbar_center, divider_p1, divider_p2) for v in p):
        raise RuntimeError("Geometry coordinates must be finite; redraw Geometry.")
    dx = divider_p2[0] - divider_p1[0]
    dy = divider_p2[1] - divider_p1[1]
    length = hypot(dx, dy)
    if length == 0:
        raise RuntimeError("Divider points must be distinct; redraw the divider in Geometry.")
    distance = (dx * (stopbar_center[1] - divider_p1[1]) -
                dy * (stopbar_center[0] - divider_p1[0])) / length
    if abs(distance) <= 0.5:
        raise RuntimeError("The stop bar must identify the traffic side of the divider; check Geometry.")
    return 1.0 if distance > 0 else -1.0


def validate_saved_geometry(record, map_grid):
    """Apply existing save/worker requirements before accepting tracking work."""
    from rasterio.crs import CRS
    from affine import Affine
    try:
        crs = CRS.from_user_input(record["crs"])
        if not crs.is_projected or crs != CRS.from_user_input(map_grid["crs"]):
            raise RuntimeError("Saved geometry and the registered map use different coordinate systems; review Geometry.")
        stopbar = [float(v) for v in record["stopbar_points_m"]]
        divider = [float(v) for v in record["divider_points_m"]]
        if len(stopbar) != 4 or len(divider) != 4 or not all(isfinite(v) for v in stopbar + divider):
            raise RuntimeError("Saved geometry requires two finite stop-line and divider points; review Geometry.")
        inverse = ~Affine(*map_grid["transform"])
        for coordinates in (stopbar, divider):
            for i in (0, 2):
                x, y = inverse * (coordinates[i] / map_grid["unit_scale"], coordinates[i+1] / map_grid["unit_scale"])
                if not (0 <= x < map_grid["size"][0] and 0 <= y < map_grid["size"][1]):
                    raise RuntimeError("Saved geometry lies outside the registered map; restore its extent or review Geometry.")
        if hypot(stopbar[2] - stopbar[0], stopbar[3] - stopbar[1]) < 0.5:
            raise RuntimeError("Stop-bar points must be at least 0.5 metres apart; review Geometry.")
        return divider_side_sign(((stopbar[0]+stopbar[2])/2, (stopbar[1]+stopbar[3])/2),
                                 tuple(divider[:2]), tuple(divider[2:]))
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Saved geometry has invalid coordinates or CRS; review Geometry.") from exc


def geometry_input_snapshot(stopbar_points_m, divider_points_m, crs):
    """Normalize the saved coordinates used by calculation and freshness checks."""
    stopbar = [float(value) for value in stopbar_points_m]
    divider = [float(value) for value in divider_points_m]
    if len(stopbar) != 4 or len(divider) != 4:
        raise RuntimeError("Geometry must contain two stop-bar and two divider points")
    return {"stopbar_center": [0.5 * (stopbar[0] + stopbar[2]), 0.5 * (stopbar[1] + stopbar[3])],
            "divider_p1": divider[:2], "divider_p2": divider[2:], "crs": crs}
