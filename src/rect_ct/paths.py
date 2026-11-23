"""Directories used by the code. Set the environment variables for your machine.

RECT_CT_WORK   : working directory (caches, checkpoints, generated reports, scores)
CT_RATE_DIR    : the `dataset` directory of your CT-RATE copy
RECT_CT_MODELS : directory holding the base models (medgemma-1.5-4b-it, RadBERT-CT-official, ...)
RECT_CT_DATA   : directory holding other inputs (segmentation features, labeler source)
"""
import os

WORK = os.environ.get("RECT_CT_WORK", "./work")
CT_RATE = os.environ.get("CT_RATE_DIR", "./CT-RATE/dataset")
MODELS = os.environ.get("RECT_CT_MODELS", "./models")
DATA = os.environ.get("RECT_CT_DATA", "./data_ext")
HF_CACHE = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
