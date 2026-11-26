import math


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate the great-circle distance in meters between two GPS coordinates."""
    earth_radius_m = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    return 2.0 * earth_radius_m * math.asin(math.sqrt(a))


def find_nearby_outage(lat: float, lon: float, active_outages: list, radius_m: float = 10.0):
    """Return the closest existing outage within radius_m, or None."""
    closest = None
    min_dist = radius_m

    for outage in active_outages:
        dist = haversine_meters(lat, lon, outage.latitude, outage.longitude)
        if dist <= min_dist:
            min_dist = dist
            closest = outage

    return closest


def compute_severity(verification_count: int, confidence: float) -> str:
    """Assign ticket severity based on repeat detections and model confidence."""
    if verification_count >= 3 or confidence >= 0.85:
        return "High"
    if verification_count == 2 or confidence >= 0.70:
        return "Medium"
    return "Low"