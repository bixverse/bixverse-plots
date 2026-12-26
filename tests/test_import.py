from inspect import signature

import pytest

import bixverse_plots
from bixverse_plots import pl


def test_version() -> None:
    assert bixverse_plots.__version__


@pytest.mark.parametrize(
    ("names", "plot"),
    [
        ("groupby sample_key", "violin_plot box_plot violin_box_plot raincloud_plot"),
        ("sample_key", "density_plot mito_plot"),
        ("groupby", "dot_plot nmf_usage_plot"),
        ("groupby sample_key annotation_key", "heatmap_plot"),
        ("groupby sample_key group_key donor_key", "composition_plot"),
        ("label_col", "volcano_plot"),
        ("x_label", "bar_plot"),
        ("show_level", "gene_trend_heatmap_plot"),
    ],
)
def test_public_argument_names(names: str, plot: str) -> None:
    for name in plot.split():
        assert set(names.split()) <= set(signature(getattr(pl, name)).parameters)
