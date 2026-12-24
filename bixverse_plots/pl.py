"""The atomic plots. Names and first arguments are those of `bixverse.pl`."""

from bixverse_plots.abundance import (
    abundance_plot,
    composition_plot,
    milo_nhood_plot,
    milo_violin_plot,
)
from bixverse_plots.activity import activity_heatmap_plot, activity_target_plot
from bixverse_plots.atac import (
    fragment_length_plot,
    lsi_depth_plot,
    peak_to_gene_plot,
    tss_profile_plot,
)
from bixverse_plots.bars import bar_plot
from bixverse_plots.de import volcano_plot
from bixverse_plots.distributions import (
    box_plot,
    raincloud_plot,
    violin_box_plot,
    violin_plot,
)
from bixverse_plots.dotplot import dot_plot, stacked_violin_plot
from bixverse_plots.expression import feature_scatter_plot, heatmap_plot
from bixverse_plots.heatmap import deg_heatmap_plot
from bixverse_plots.maps import embedding_plot, feature_plot, paga_plot
from bixverse_plots.metacells import metacell_embedding_plot
from bixverse_plots.nmf import (
    nmf_usage_plot,
)
from bixverse_plots.preprocessing import hvg_plot
from bixverse_plots.programmes import (
    program_heatmap_plot,
    program_similarity_plot,
)
from bixverse_plots.qc import density_plot, joint_plot, mito_plot
from bixverse_plots.trajectories import (
    gene_trend_heatmap_plot,
    trajectory_plot,
)
from bixverse_plots.trends import flow_plot, gene_trend_plot, program_plot

__all__ = [
    "abundance_plot",
    "activity_heatmap_plot",
    "activity_target_plot",
    "bar_plot",
    "box_plot",
    "composition_plot",
    "deg_heatmap_plot",
    "density_plot",
    "dot_plot",
    "embedding_plot",
    "feature_plot",
    "feature_scatter_plot",
    "flow_plot",
    "fragment_length_plot",
    "gene_trend_heatmap_plot",
    "gene_trend_plot",
    "heatmap_plot",
    "hvg_plot",
    "joint_plot",
    "lsi_depth_plot",
    "metacell_embedding_plot",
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
    "stacked_violin_plot",
    "trajectory_plot",
    "tss_profile_plot",
    "violin_box_plot",
    "violin_plot",
    "volcano_plot",
]
