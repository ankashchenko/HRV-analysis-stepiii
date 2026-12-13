"""Dataclasses used in the pipeline."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DescriptiveMetrics:
    mean: float
    sdnn: float
    cv: float
    rmssd: float
    autocorrelation: np.ndarray


@dataclass
class SpectrumMetrics:
    mode_amplitude: float
    mode: float
    variation_range: float
    stress_index: float


@dataclass
class FrequencyMetrics:
    all_frequencies: float
    hf_all: float
    lf_all: float
    vlf_all: float
    ulf_all: float
    centralization_idx: float
    vagosympathetic_interaction_idx: float
    nc_activation_idx: float
    fluctuation: float
    lf_hf: float
    hurst_index: float


@dataclass
class FilteringStats:
    original_length: int
    removed_outliers: int
    removed_extrasystoles: int
    filtered_length: int


@dataclass
class TimeAxis:
    time_axis: list[float]
    filtered_data_series: pd.Series


@dataclass
class FourierTransformationData:
    fdata: np.ndarray
    frequency: np.ndarray
    cutted_data: np.ndarray
    fdata_normalized: np.ndarray


@dataclass
class PipelineResult:
    subject: str
    mean: float
    sdnn: float
    rmssd: float
    lf_hf: float
    stress_index: float
    hurst_index: float
    state: str
