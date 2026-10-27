"""Fictional, symmetric distance fixtures; no geolocation or external map service."""

VERSION = "distance-demo-v1"
LOCATIONS = {
    "office-may": "Văn phòng Mây (demo)",
    "central-station": "Ga Trung Tâm (demo)",
    "demo-airport": "Sân bay Demo",
    "demo-hotel": "Khách sạn Demo",
}
# Illustrative kilometres, not actual road distances or routing recommendations.
DISTANCES_KM = {
    frozenset(("office-may", "central-station")): 8.5,
    frozenset(("office-may", "demo-airport")): 28.0,
    frozenset(("central-station", "demo-airport")): 24.0,
    frozenset(("central-station", "demo-hotel")): 3.0,
}


def locations():
    return [{"id": key, "name": name} for key, name in LOCATIONS.items()]
