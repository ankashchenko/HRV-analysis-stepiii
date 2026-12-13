"""Functions that calculate multiple metrics."""


import nolds
import numpy as np
from models import (
    DescriptiveMetrics,
    FrequencyMetrics,
    SpectrumMetrics,
)

# round and time metrics parameters
MODE_AMPLITUDE_DP = 4
REFERENCE_MODE = 975.00
MIN_ELEMENT_NUMBER = 2

HF_UP, HF_DOWN = 0.4, 0.15
LF_UP, LF_DOWN = 0.15, 0.04
VLF_UP, VLF_DOWN = 0.04, 0.015
ULF_UP, UPF_DOWN = 0.015, 0

HISTOGRAM_LOWER_LIMIT = 400
HISTOGRAM_UPPER_LIMIT = 1300
HISTOGRAM_STEP = 50
HISTOGRAM_PARAMETERS = range(
    HISTOGRAM_LOWER_LIMIT,
    HISTOGRAM_UPPER_LIMIT,
    HISTOGRAM_STEP,
)


# @dataclass
# class DescriptiveMetrics:
#     mean: float
#     sdnn: float
#     cv: float
#     rmssd: float
#     autocorrelation: np.ndarray


# @dataclass
# class SpectrumMetrics:
#     mode_amplitude: float
#     mode: float
#     variation_range: float
#     stress_index: float


# @dataclass
# class FrequencyMetrics:
#     all_frequencies: float
#     hf_all: float
#     lf_all: float
#     vlf_all: float
#     ulf_all: float
#     centralization_idx: float
#     vagosympathetic_interaction_idx: float
#     nc_activation_idx: float
#     fluctuation: float
#     lf_hf: float
#     hurst_index: float


def obtain_descriptive_metrics(filtered_data: list[float]) -> DescriptiveMetrics:
    """Calculate time-domain descriptive metrics.

    Args:
        filtered_data: Filtered intervals in milliseconds.
            Must contain at least two values.

    Returns:
        Dict:
            - Mean interval (ms).
            - SDNN (ms).
            - CV (%).
            - RMSSD (ms).

    Raises:
        ValueError: If fewer than two RR intervals are provided.
    """
    if len(filtered_data) < MIN_ELEMENT_NUMBER:
        raise ValueError(f"At least {MIN_ELEMENT_NUMBER} intervals are required.")
    mean = float(np.mean(filtered_data))
    sdnn = float(np.std(filtered_data, ddof=1))
    cv = float(sdnn / mean * 100)
    rmssd = float(np.sqrt(np.mean(np.diff(filtered_data) ** 2)))
    x = np.asarray(filtered_data, dtype=float)
    centered_x = x - mean
    autocorrelation = np.correlate(centered_x, centered_x, mode="full")[
        len(centered_x) - 1 :
    ] / np.sum(centered_x**2)

    return DescriptiveMetrics(
        mean=mean,
        sdnn=sdnn,
        cv=cv,
        rmssd=rmssd,
        autocorrelation=autocorrelation,
    )


def obtain_spectrum_metrics(filtered_data: list[float]) -> SpectrumMetrics:
    """Calculate spectrum metrics based on the RR interval histogram.

    Args:
        filtered_data: Filtered RR intervals in milliseconds.

    Returns:
        Dict:
            - mode_amplitude: Percentage of intervals in the modal
            histogram bin (%).
            - reference mode value.
            - variation_range: Estimated variation range (ms).
            - stress_index: Baevsky's stress index.
    """
    histogram_counts, _ = np.histogram(filtered_data, bins=HISTOGRAM_PARAMETERS)
    mode_amplitude = max(histogram_counts) / len(filtered_data) * 100
    variation_range = 0

    for interval in histogram_counts:
        if interval != 0:
            variation_range += HISTOGRAM_STEP
    stress_index = mode_amplitude / (2 * REFERENCE_MODE * variation_range) * 1000000
    return SpectrumMetrics(
        mode_amplitude=mode_amplitude,
        mode=REFERENCE_MODE,
        variation_range=variation_range,
        stress_index=stress_index,
    )


def count_frequency(
    frequency: np.ndarray,
    fourier_tr_data: np.ndarray,
    upper_range: float,
    lower_range: float,
) -> float:
    mask = (frequency >= lower_range) & (frequency < upper_range)
    return np.sum(fourier_tr_data[mask])


def obtain_frequency_metrics(
    fdata: np.ndarray,
    frequency: np.ndarray,
    filtered_data: list[float],
) -> FrequencyMetrics:
    """Calculate frequency metrics.

    Args:
        fdata: Fourier transform coefficients
        frequency: Frequency bins corresponding to Fourier coefficients.
        filtered_data: Filtered RR intervals in milliseconds.

    Returns:
        Dict with several frequency metrics
    """
    fourier_tr_data = np.abs(np.power(fdata, 2))
    hf = count_frequency(frequency, fourier_tr_data, HF_UP, HF_DOWN)
    lf = count_frequency(frequency, fourier_tr_data, LF_UP, LF_DOWN)
    vlf = count_frequency(frequency, fourier_tr_data, VLF_UP, VLF_DOWN)
    ulf = count_frequency(frequency, fourier_tr_data, ULF_UP, UPF_DOWN)

    all_frequencies = hf + lf + vlf + ulf

    hurst_index = nolds.hurst_rs(filtered_data, fit="poly")
    fluctuation = nolds.dfa(filtered_data)
    lf_hf = lf / hf

    return FrequencyMetrics(
        all_frequencies=all_frequencies,
        hf_all=hf / all_frequencies,
        lf_all=lf / all_frequencies,
        vlf_all=vlf / all_frequencies,
        ulf_all=ulf / all_frequencies,
        centralization_idx=(vlf + lf) / hf,
        vagosympathetic_interaction_idx=lf / hf,
        nc_activation_idx=lf / vlf,
        fluctuation=fluctuation,
        lf_hf=lf_hf,
        hurst_index=hurst_index,
    )
