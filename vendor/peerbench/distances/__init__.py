"""Distance registry. All distance functions return symmetric H x H float64 matrices with zero diagonal."""
from .energy import energy_matrix
from .mmd import mmd_matrix, median_bandwidth
from .sliced import SlicedW1
from .marginal import marginal_matrix, marginal_family, build_feature_info
from .aggregate import aggregate_matrix, aggregate_family
from .categorical import profile_matrix

REGISTRY = {"energy": energy_matrix, "mmd": mmd_matrix, "sliced": SlicedW1, "marginal": marginal_matrix,
            "aggregate": aggregate_matrix, "aggregate_smd": aggregate_matrix, "robson": profile_matrix,
            "doc": energy_matrix}
