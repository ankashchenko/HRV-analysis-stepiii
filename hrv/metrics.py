"""Functions that calculate multiple metrics."""

import nolds
import numpy as np
from constants import (
    HF_DOWN,
    HF_UP,
    HISTOGRAM_PARAMETERS,
    HISTOGRAM_STEP,
    LF_DOWN,
    LF_UP,
    MIN_ELEMENT_NUMBER,
    REFERENCE_MODE,
    ULF_UP,
    UPF_DOWN,
    VLF_DOWN,
    VLF_UP,
)
from models import FrequencyDomainMetrics, HistogramMetrics, NonlinearMetrics, TimeDomainMetrics


def obtain_time_domain_metrics(filtered_data: list[float]) -> TimeDomainMetrics:
    """Calculate time-domain descriptive metrics.

    Args:
        filtered_data: Filtered intervals in milliseconds.
            Must contain at least two values.

    Returns:
        DescriptiveMetrics: Mean, SDNN, coefficient of variation,
            RMSSD and autocorrelation of the filtered RR intervals.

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

    return TimeDomainMetrics(
        mean=mean,
        sdnn=sdnn,
        cv=cv,
        rmssd=rmssd,
        autocorrelation=autocorrelation,
    )


def obtain_histogram_metrics(filtered_data: list[float]) -> HistogramMetrics:
    """Calculate spectrum metrics based on the RR interval histogram.

    Args:
        filtered_data: Filtered RR intervals in milliseconds.

    Returns:
        SpectrumMetrics: Histogram-based metrics, including mode amplitude,
            reference mode, variation range and Baevsky's stress index.
    """
    histogram_counts, _ = np.histogram(filtered_data, bins=HISTOGRAM_PARAMETERS)
    mode_amplitude = max(histogram_counts) / len(filtered_data) * 100
    variation_range = 0

    for interval in histogram_counts:
        if interval != 0:
            variation_range += HISTOGRAM_STEP
    stress_index = mode_amplitude / (2 * REFERENCE_MODE * variation_range) * 1000000
    return HistogramMetrics(
        mode_amplitude=mode_amplitude,
        reference_mode=REFERENCE_MODE,
        variation_range=variation_range,
        stress_index=stress_index,
    )


def count_frequency(
    frequency: np.ndarray,
    fourier_tr_data: np.ndarray,
    upper_range: float,
    lower_range: float,
) -> float:
    """Calculate the sum of spectral power within a frequency band.

    Args:
        frequency: Frequency bins corresponding to Fourier coefficients.
        fourier_tr_data: Squared magnitudes of Fourier coefficients.
        upper_range: Upper frequency boundary (exclusive).
        lower_range: Lower frequency boundary (inclusive).

    Returns:
        Sum of spectral power within the specified frequency band.
    """
    mask = (frequency >= lower_range) & (frequency < upper_range)
    return float(np.sum(fourier_tr_data[mask]))


def obtain_frequency_domain_metrics(
    fdata: np.ndarray,
    frequency: np.ndarray,
) -> FrequencyDomainMetrics:
    """Calculate frequency metrics.

    Args:
        fdata: Fourier transform coefficients
        frequency: Frequency bins corresponding to Fourier coefficients.
        filtered_data: Filtered RR intervals in milliseconds.

    Returns:
        FrequencyMetrics: Relative spectral powers, frequency-domain
            indices, DFA fluctuation exponent and Hurst exponent.
    """
    fourier_tr_data = np.abs(np.power(fdata, 2))
    hf = count_frequency(frequency, fourier_tr_data, HF_UP, HF_DOWN)
    lf = count_frequency(frequency, fourier_tr_data, LF_UP, LF_DOWN)
    vlf = count_frequency(frequency, fourier_tr_data, VLF_UP, VLF_DOWN)
    ulf = count_frequency(frequency, fourier_tr_data, ULF_UP, UPF_DOWN)

    all_frequencies = hf + lf + vlf + ulf
    lf_hf = lf / hf

    return FrequencyDomainMetrics(
        all_frequencies=all_frequencies,
        hf_all=hf / all_frequencies,
        lf_all=lf / all_frequencies,
        vlf_all=vlf / all_frequencies,
        ulf_all=ulf / all_frequencies,
        centralization_idx=(vlf + lf) / hf,
        vagosympathetic_interaction_idx=lf / hf,
        nc_activation_idx=lf / vlf,
        lf_hf=lf_hf,
    )


def obtain_nonlinear_metrics(
    filtered_data: list[float],
) -> NonlinearMetrics:
    """Calculate nonlinear HRV metrics using DFA and Hurst analysis."""
    hurst_index = nolds.hurst_rs(filtered_data, fit="poly")
    dfa_fluctuation = nolds.dfa(filtered_data)

    return NonlinearMetrics(
        hurst_index=hurst_index,
        dfa_fluctuation=dfa_fluctuation,
    )
