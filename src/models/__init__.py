from .registry import register_model, create_model, list_models, is_classical

# Import model modules so @register_model decorators execute
from . import tinyhar  # noqa: F401
