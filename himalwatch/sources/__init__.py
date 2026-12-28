from .base import BANDS, Chip, ImagerySource, Scene


def open_source(cfg) -> ImagerySource:
    if cfg["source"] == "simulated":
        from .simulated import SimulatedSource
        return SimulatedSource(cfg)
    if cfg["source"] == "simulated-hard":
        from .simulated import HardSource
        return HardSource(cfg)
    from .satellite import SatelliteSource
    return SatelliteSource(cfg)
