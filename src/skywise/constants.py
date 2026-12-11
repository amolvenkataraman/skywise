"""Fixed values: time-scale offsets, IAU 2012 and IERS 2010 constants, and the WGS 84 ellipsoid."""

import math

J2000_JD = 2451545.0  # 2000 January 1, 12h TT, the epoch every time in skywise counts from
DAYS_PER_CENTURY = 36525.0
SECONDS_PER_DAY = 86400.0
TT_MINUS_TAI = 32.184  # seconds, exactly

TAU = 2.0 * math.pi
ARCSEC = math.pi / 648000.0  # radians

AU_KM = 149597870.7  # IAU 2012 Resolution B2, exactly
LIGHT_KM_S = 299792.458
LIGHT_AU_PER_DAY = LIGHT_KM_S * SECONDS_PER_DAY / AU_KM
SUN_SCHWARZSCHILD_AU = 1.97412574336e-8  # 2GM/c^2 for the Sun, as ERFA uses for light deflection

EARTH_EQUATORIAL_KM = 6378.137  # WGS 84
EARTH_FLATTENING = 1.0 / 298.257223563  # WGS 84
EARTH_TURNS_PER_UT1_DAY = 1.00273781191135448  # the Earth rotation angle's rate (IAU 2000)
