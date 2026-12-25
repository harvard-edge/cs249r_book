"""How soon a signal can return from a distant site over fiber.

If you know only the endpoints, use ``calc_great_circle_distance`` first. A cable usually takes
a longer route. Use its actual one-way length in ``calc_network_latency_ms`` when you know it.
"""

from __future__ import annotations

import math

from mlsysim.core.units import ureg
from .constants import EARTH_MEAN_RADIUS, SPEED_OF_LIGHT_FIBER_KM_S

from ._units import _ensure_unit


def calc_network_latency_ms(distance_km):
    """Calculate the round-trip propagation floor for an optical-fiber path.

    The clock starts when the signal leaves and stops when the reply returns. Even an immediate
    reply has to travel the full route back.

    Parameters
    ----------
    distance_km : Quantity or float
        Nonnegative one-way fiber-route length; bare numbers mean kilometers.

    Returns
    -------
    float
        Round-trip propagation duration in milliseconds.

    Notes
    -----
    Equation: RTT = 2 d/vfiber, using SPEED_OF_LIGHT_FIBER_KM_S.

    Assumptions: Both directions have the supplied route length and the registry's
    constant propagation speed.

    Excludes: Switching, queueing, serialization, transceiver processing, and route
    stretch if supplied distance is geographic.

    References
    ----------
    Derivation: distance divided by speed gives one-way travel time; the return
    path doubles it. The propagation speed is SPEED_OF_LIGHT_FIBER_KM_S in
    mlsysim.physics.constants, a teaching value of 200,000 km/s. That value is this
    package's assumption and has no published source.

    Examples
    --------
    >>> calc_network_latency_ms(200) == 2 * calc_network_latency_ms(100)
    True
    """
    d = _ensure_unit(distance_km, ureg.kilometer, "distance_km")
    round_trip_s = (d * 2) / SPEED_OF_LIGHT_FIBER_KM_S
    return round_trip_s.m_as(ureg.millisecond)


def calc_great_circle_distance(lat1_deg, lon1_deg, lat2_deg, lon2_deg):
    """Calculate spherical great-circle distance between geographic coordinates.

    Lines of longitude converge near the poles. The cosine factors shrink the contribution of a
    longitude difference as the sites move away from the equator.

    Parameters
    ----------
    lat1_deg : float
        First latitude in degrees, conventionally in [-90, 90].
    lon1_deg : float
        First longitude in degrees, conventionally in [-180, 180].
    lat2_deg : float
        Second latitude in degrees, conventionally in [-90, 90].
    lon2_deg : float
        Second longitude in degrees, conventionally in [-180, 180].

    Returns
    -------
    Quantity
        Shortest spherical surface distance in kilometers.

    Notes
    -----
    Equation: ``d = 2*R*asin(sqrt(h))``, where R is the mean Earth radius and
    ``h = sin(dphi/2)**2 + cos(phi1)*cos(phi2)*sin(dlambda/2)**2``. Angles are in radians.

    Assumptions: Earth is a sphere; input coordinates refer to points on its surface.

    Excludes: Ellipsoidal geodesy, terrain, cable-route detours, and network delay.

    References
    ----------
    Derivation: the haversine identity converts the central angle between
    spherical coordinates to an arc length R times angle. EARTH_MEAN_RADIUS
    is sourced in mlsysim.physics.constants.

    Examples
    --------
    >>> calc_great_circle_distance(0, 0, 0, 0).magnitude == 0
    True
    >>> calc_great_circle_distance(0, 0, 0, 90) == calc_great_circle_distance(0, 90, 0, 0)
    True
    """
    la1, lo1, la2, lo2 = map(math.radians, (lat1_deg, lon1_deg, lat2_deg, lon2_deg))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    # Roundoff near opposite points can put the argument of asin outside its domain.
    h = min(1.0, max(0.0, h))
    return (2 * math.asin(math.sqrt(h)) * EARTH_MEAN_RADIUS).to(ureg.kilometer)
