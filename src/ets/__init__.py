"""carbon-ets-mfg-equilibrium: Cap-and-Trade Mean-Field Games, EU ETS MSR & CBAM Leakage Engine."""

from .backend import CPP_AVAILABLE, active_backend

__version__ = "1.0.0"
__all__ = ["CPP_AVAILABLE", "active_backend", "__version__"]
