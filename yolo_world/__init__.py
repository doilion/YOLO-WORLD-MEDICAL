# Copyright (c) Tencent Inc. All rights reserved.
try:
    # Python 3.8+
    import importlib.metadata as importlib_metadata
except ImportError:
    # Python < 3.8
    import importlib_metadata

try:
    __version__ = importlib_metadata.version(__package__ or __name__)
except (importlib_metadata.PackageNotFoundError, AttributeError):
    __version__ = '0.0.0'


from .models import *  # noqa
from .datasets import *  # noqa
from .engine import *  # noqa
from .evaluation import *  # noqa
