"""Atmospheric refraction near the horizon and the standard horizons for rising and setting."""

import numpy as np

# The Sun and Moon rise when the upper limb meets the horizon; refraction there is taken as 34′,
# the value the Astronomical Almanac and USNO use.
HORIZON_REFRACTION_DEG = 34.0 / 60.0
_LOWEST_DEG = -1.0  # below this the formula diverges; altitudes lower than this are left unrefracted


def refraction(true_altitude, pressure: float = 1010.0, temperature: float = 10.0):
    """How much the air lifts a body at `true_altitude` (degrees), in degrees.

    Sæmundsson's formula (Sky & Telescope, 1986; as in Meeus, Astronomical Algorithms, ch. 16),
    scaled by pressure (hPa) and temperature (°C); within about 0.1′ of Bennett's tables above 5°.
    """
    h = np.asarray(true_altitude, dtype=float)
    r = 1.02 / np.tan(np.radians(h + 10.3 / (h + 5.11))) / 60.0
    r = r * (pressure / 1010.0) * (283.0 / (273.0 + temperature))
    return np.where(h >= _LOWEST_DEG, np.maximum(r, 0.0), 0.0)
