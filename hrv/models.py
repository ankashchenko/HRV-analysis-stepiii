"""Dataclasses used in the pipeline."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class TimeDomainMetrics:
    """Time-domain statistical metrics calculated from RR intervals.

    Attributes:
        mean: Mean RR interval in milliseconds.
        sdnn: Standard deviation of RR intervals in milliseconds.
        cv: Coefficient of variation of RR intervals in percent.
        rmssd: Root mean square of successive RR interval differences
            in milliseconds.
        autocorrelation: Autocorrelation sequence of RR intervals.
    """

    mean: float
    sdnn: float
    cv: float
    rmssd: float
    autocorrelation: np.ndarray


@dataclass
class HistogramMetrics:
    """Geometric and histogram-based HRV metrics.

    Attributes:
        mode_amplitude: Percentage of RR intervals in the modal histogram bin.
        reference_mode: Reference RR interval used in the stress index calculation,
            in milliseconds.
        variation_range: Estimated variation range of RR intervals
            in milliseconds.
        stress_index: Baevsky's stress index.
    """

    mode_amplitude: float
    reference_mode: float
    variation_range: float
    stress_index: float


@dataclass
class FrequencyDomainMetrics:
    """Frequency-domain and nonlinear HRV metrics.

    Attributes:
        all_frequencies: Total spectral power across the analyzed frequency bands.
        hf_all: Relative HF power.
        lf_all: Relative LF power.
        vlf_all: Relative VLF power.
        ulf_all: Relative ULF power.
        centralization_idx: Centralization index.
        vagosympathetic_interaction_idx: Vagosympathetic interaction index.
        nc_activation_idx: Subcortical nerve center activation index.
        fluctuation: Detrended fluctuation analysis (DFA) exponent.
        lf_hf: Ratio of LF to HF power.
        hurst_index: Hurst exponent.
    """

    all_frequencies: float
    hf_all: float
    lf_all: float
    vlf_all: float
    ulf_all: float
    centralization_idx: float
    vagosympathetic_interaction_idx: float
    nc_activation_idx: float
    lf_hf: float


@dataclass
class NonlinearMetrics:
    """Nonlinear HRV metrics."""

    hurst_index: float
    dfa_fluctuation: float


@dataclass
class FilteringStats:
    """Statistics describing RR interval filtering.

    Attributes:
        original_length: Number of RR intervals before filtering.
        removed_outliers: Number of outlier intervals removed.
        removed_extrasystoles: Number of extrasystolic intervals removed.
        filtered_length: Number of RR intervals remaining after filtering.
    """

    original_length: int
    removed_outliers: int
    removed_extrasystoles: int
    filtered_length: int


@dataclass
class TimeAxis:
    """Time-axis data associated with the filtered RR intervals.

    Attributes:
        time_axis: Time points corresponding to the RR intervals.
        filtered_data_series: Filtered RR intervals stored as a pandas Series.
    """

    time_axis: list[float]
    filtered_data_series: pd.Series


@dataclass
class FourierTransformationData:
    """Results of the Fourier transformation of RR interval data.

    Attributes:
        fdata: Complex Fourier transformation coefficients.
        frequency: Frequency bins corresponding to the Fourier coefficients.
        cutted_data: Frequency bins retained for the analyzed spectrum.
        fdata_normalized: Doubled squared magnitudes of the Fourier
            coefficients for the retained frequency bins..
    """

    fdata: np.ndarray
    frequency: np.ndarray
    cutted_data: np.ndarray
    fdata_normalized: np.ndarray


@dataclass
class PipelineResult:
    """Summary of HRV analysis results for a single sample.

    Attributes:
        subject: Unique sample identifier.
        mean: Mean RR interval in milliseconds.
        sdnn: Standard deviation of RR intervals in milliseconds.
        rmssd: Root mean square of successive RR interval differences
            in milliseconds.
        lf_hf: Ratio of LF to HF power.
        stress_index: Baevsky's stress index.
        hurst_index: Hurst exponent.
        state: Classified physiological state based on HRV metrics.
    """

    subject: str
    mean: float
    sdnn: float
    rmssd: float
    lf_hf: float
    stress_index: float
    hurst_index: float
    state: str


@dataclass
class PlotData:
    """Data required to generate HRV plots.

    Attributes:
        descriptive_metrics: Calculated time-domain metrics.
        fourier_transform_results: Fourier transformation results.
        time_axis: Time-axis data for filtered RR intervals.
        filtered_data: Filtered RR intervals.
    """

    time_domain_metrics: TimeDomainMetrics
    nonlinear_metrics: NonlinearMetrics
    fourier_transform_results: FourierTransformationData
    time_axis: TimeAxis
    filtered_data: list[float]


@dataclass
class PhysiologicalState:
    """Represent independent HRV state assessments.

    Attributes:
        variability: HRV variability classification based on SDNN.
        regulation: Regulatory state based on the stress index,
            or None if no classification threshold is exceeded.
    """

    variability: str
    regulation: str | None
