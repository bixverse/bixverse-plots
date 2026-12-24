"""Publication-ready single cell plots, and panels made of them."""

from importlib.metadata import version

from bixverse_plots import pl
from bixverse_plots.look import lineage_colours, sample_colours
from bixverse_plots.panels import Panel, Plot, panel

__all__ = ["Panel", "Plot", "lineage_colours", "panel", "pl", "sample_colours"]
__version__ = version("bixverse-plots")
