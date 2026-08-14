from .base import HARData
from .preprocessing import sliding_window, normalize
from .uci_har import load_uci_har
from .pamap2 import load_pamap2, load_pamap2_6
from .opportunity import load_opportunity
from .wisdm import load_wisdm
from .features import extract_features

DATASET_LOADERS = {
    "uci_har": load_uci_har,
    "pamap2": load_pamap2,
    "pamap2_6": load_pamap2_6,
    "opportunity": load_opportunity,
    "wisdm": load_wisdm,
}
