# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""TheraPep-AI: Therapeutic peptide function prediction from sequences."""

from importlib import metadata

VERSION = metadata.version("therapep-ai")

from .model import *
from .data import *
from .evaluate import *
from .model import *
from .motifs import *
from .statistics import *
from .postprocess import *
from .predict import *
from .train import *
