"""Instants and time scales: UTC as people use it, TT for positions, UT1 for the Earth's rotation."""

from .instant import Time, at
from .scales import TimeScale

__all__ = ["Time", "TimeScale", "at"]
