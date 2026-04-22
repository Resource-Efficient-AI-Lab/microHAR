from .registry import register_model, create_model, list_models, is_classical

# Import model modules so @register_model decorators execute
from . import tinyhar  # noqa: F401
from . import deepconvlstm  # noqa: F401
from . import tcn  # noqa: F401
from . import mlp_mixer  # noqa: F401
from . import mlp_har  # noqa: F401
from . import mobilenet  # noqa: F401
from . import tinierhar  # noqa: F401
from . import xtinyhar  # noqa: F401
from . import microbi_convlstm  # noqa: F401
from . import hybrids  # noqa: F401
