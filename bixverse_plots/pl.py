"""The atomic plots. Those that `bixverse.pl` has too go by its names."""

from bixverse_plots.abundance import (
    composition_plot,
    milo_forest_plot,
    milo_nhood_plot,
    milo_violin_plot,
)
from bixverse_plots.activity import activity_heatmap_plot, activity_target_plot
from bixverse_plots.atac import (
    fragment_length_plot,
    peak_to_gene_plot,
    tss_profile_plot,
)
from bixverse_plots.bars import bar_plot
from bixverse_plots.de import volcano_heatmap_plot, volcano_plot
from bixverse_plots.distributions import (
    box_plot,
    raincloud_plot,
    violin_box_plot,
    violin_plot,
)
from bixverse_plots.dotplot import dot_plot
from bixverse_plots.expression import heatmap_plot
from bixverse_plots.maps import embedding_plot, feature_plot, paga_plot
from bixverse_plots.metacells import metacell_embedding_plot
from bixverse_plots.nmf import nmf_usage_plot
from bixverse_plots.preprocessing import hvg_plot
from bixverse_plots.programmes import (
    program_heatmap_plot,
    program_similarity_plot,
)
from bixverse_plots.qc import density_plot, mito_plot
from bixverse_plots.trajectories import (
    gene_trend_heatmap_plot,
    trajectory_plot,
)
from bixverse_plots.trends import gene_trend_plot, program_plot

__all__ = [
    "activity_heatmap_plot",
    "activity_target_plot",
    "bar_plot",
    "box_plot",
    "composition_plot",
    "density_plot",
    "dot_plot",
    "embedding_plot",
    "feature_plot",
    "fragment_length_plot",
    "gene_trend_heatmap_plot",
    "gene_trend_plot",
    "heatmap_plot",
    "hvg_plot",
    "metacell_embedding_plot",
    "milo_forest_plot",
    "milo_nhood_plot",
    "milo_violin_plot",
    "mito_plot",
    "nmf_usage_plot",
    "paga_plot",
    "peak_to_gene_plot",
    "program_heatmap_plot",
    "program_plot",
    "program_similarity_plot",
    "raincloud_plot",
    "trajectory_plot",
    "tss_profile_plot",
    "violin_box_plot",
    "violin_plot",
    "volcano_heatmap_plot",
    "volcano_plot",
]
