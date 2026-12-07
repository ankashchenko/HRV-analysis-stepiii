"""Functions that calculate multiple metrics."""

import nolds
import numpy as np

# round and time metrics parameters
DECIMAL_PLACES = 2
MODE_AMPLITUDE_DP = 4
REFERENCE_MODE = 975.00
MIN_ELEMENT_NUMBER = 2

HISTOGRAM_LOWER_LIMIT = 400
HISTOGRAM_UPPER_LIMIT = 1300
HISTOGRAM_STEP = 50
HISTOGRAM_PARAMETERS = range(HISTOGRAM_LOWER_LIMIT, HISTOGRAM_UPPER_LIMIT, HISTOGRAM_STEP)


def obtain_descriptive_metrics(filtered_data: list[float]) -> dict[str, float]:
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
    mean = float(np.round(np.mean(filtered_data), DECIMAL_PLACES))
    sdnn = float(np.round(np.std(filtered_data, ddof=1), DECIMAL_PLACES))
    cv = float(np.round(sdnn / mean * 100, DECIMAL_PLACES))
    rmssd = float(np.round(np.sqrt(np.mean(np.diff(filtered_data) ** 2)), DECIMAL_PLACES))

    return {"mean": mean, "sdnn": sdnn, "cv": cv, "rmssd": rmssd}


def obtain_spectrum_metrics(filtered_data: list[float]) -> dict[str, float]:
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

    mode_amplitude = np.round((max(histogram_counts) / len(filtered_data) * 100), MODE_AMPLITUDE_DP)
    variation_range_value = 0

    for interval in histogram_counts:
        if interval != 0:
            variation_range_value += 50
    variation_range = np.round(variation_range_value, DECIMAL_PLACES)

    stress_index = np.round(
        (mode_amplitude / (2 * REFERENCE_MODE * variation_range) * 1000000), DECIMAL_PLACES
    )
    return {
        "mode_amplitude": mode_amplitude,
        "mode": REFERENCE_MODE,
        "variation_range": variation_range,
        "stress_index": stress_index,
    }


def obtain_frequency_metrics(
    fdata: np.ndarray,
    frequency: np.ndarray,
    filtered_data: list[float],
    ) -> dict[str, float]:
    """Calculate frequency metrics.

    Args:
        fdata: Fourier transform coefficients
        frequency: Frequency bins corresponding to Fourier coefficients.
        filtered_data: Filtered RR intervals in milliseconds.

    Returns:
        Dict with several frequency metrics
    """
    # todo: add ranges
    data = np.abs(np.power(fdata, 2))
    # high frequency
    hf_up, hf_down = 0.4, 0.15
    hf = 0
    for i in range(len(frequency)):
        if frequency[i] >= hf_down and frequency[i] < hf_up:
            hf += data[i]
    # low frequency
    lf_up, lf_down = 0.15, 0.04
    lf = 0
    for i in range(len(frequency)):
        if frequency[i] >= lf_down and frequency[i] < lf_up:
            lf += data[i]
    # very low frequency
    vlf_up, vlf_down = 0.04, 0.015
    vlf = 0
    for i in range(len(frequency)):
        if frequency[i] >= vlf_down and frequency[i] < vlf_up:
            vlf += data[i]
    # ultra low frequency
    ulf_up, ulf_down = 0.015, 0
    ulf = 0
    for i in range(len(frequency)):
        if frequency[i] >= ulf_down and frequency[i] <= ulf_up:
            ulf += data[i]

    all_frequencies = hf + lf + vlf + ulf

    hurstindex = np.round(nolds.hurst_rs(filtered_data, fit="poly"), DECIMAL_PLACES)
    fluctuation = nolds.dfa(filtered_data)
    lf_hf = np.round((lf / hf), DECIMAL_PLACES)

    return {
        "all_frequencies": np.round(all_frequencies, DECIMAL_PLACES),
        "hf_all": np.round(hf / all_frequencies, DECIMAL_PLACES),
        "lf_all": np.round(lf / all_frequencies, DECIMAL_PLACES),
        "vlf_all": np.round(vlf / all_frequencies, DECIMAL_PLACES),
        "ulf_all": np.round(ulf / all_frequencies, DECIMAL_PLACES),
        "centralization_idx": np.round((vlf + lf) / hf, DECIMAL_PLACES),
        "vagosympathetic_intersaction_idx": np.round(lf / hf, DECIMAL_PLACES),
        "NC_activation_idx": np.round(lf / vlf, DECIMAL_PLACES),
        "fluctuation": np.round(fluctuation, DECIMAL_PLACES),
        "lf_hf": lf_hf,
        "hurstindex": hurstindex,
    }
