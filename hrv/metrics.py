import numpy as np
from typing import List, Tuple, Dict
import pandas as pd
import nolds


# round and time metrics parameters
DECIMAL_PLACES = 2
MODE_AMPLITUDE_DP = 4
REFERENCE_MODE = 975.00
MIN_ELEMENT_NUMBER=2

HISTOGRAM_LOWER_LIMIT = 400
HISTOGRAM_UPPER_LIMIT = 1300
HISTOGRAM_STEP = 50
HISTOGRAM_PARAMETERS = range(HISTOGRAM_LOWER_LIMIT,
                             HISTOGRAM_UPPER_LIMIT,
                             HISTOGRAM_STEP)

def obtain_descriptive_metrics(filtered_data: List[float]) -> Dict:
    """
    Calculate time-domain descriptive metrics.

    Args:
        filtered_data: Filtered intervals in milliseconds.
            Must contain at least two values.

    Returns:
        Dict:
            - Mean interval (ms).
            - SDNN (ms).
            - RMSSD (ms).

    Raises:
        ValueError: If fewer than two RR intervals are provided.
    """

    if len(filtered_data) <= MIN_ELEMENT_NUMBER:
        raise ValueError(
            f"At least {MIN_ELEMENT_NUMBER} intervals are required."
        )
    else:
        mean = np.round(np.mean(filtered_data), DECIMAL_PLACES)   
        sdnn = np.round(np.std(filtered_data, ddof=1), DECIMAL_PLACES)    
        cv = np.round((sdnn / mean * 100), DECIMAL_PLACES)    
        rmssd = np.round(np.sqrt(np.mean(np.diff(filtered_data)**2)), DECIMAL_PLACES)

        return {"mean": mean, 
                "sdnn": sdnn, 
                "cv": cv,
                "rmssd": rmssd}


def obtain_spectrum_metrics(filtered_data: List) -> Dict:
    """
    Calculate spectrum metrics based on the RR interval histogram.

    Args:
        filtered_data: Filtered RR intervals in milliseconds.
            Must contain at least two values.

    Returns:
        Dict:
            - mode_amplitude: Percentage of intervals in the modal
            histogram bin (%).
            - variation_range: Estimated variation range (ms).
            - stress_index: Baevsky's stress index (conventional units).
    """
    histogram_counts, _ = np.histogram(
        filtered_data,
        bins=HISTOGRAM_PARAMETERS
    )

    mode_amplitude = np.round((max(histogram_counts) / len(filtered_data) * 100), MODE_AMPLITUDE_DP)
    variation_range_value = 0

    for interval in histogram_counts:
        if interval != 0:
            variation_range_value += 50
    variation_range = np.round(variation_range_value, DECIMAL_PLACES)

    index_of_regulatory_strain = np.round((mode_amplitude / (2 * REFERENCE_MODE * variation_range) * 1000000), DECIMAL_PLACES)
    return {"mode_amplitude": mode_amplitude,
            "mode": REFERENCE_MODE,
            "variation_range": variation_range,
            "index_of_regulatory_strain": index_of_regulatory_strain}


def obtain_frequency_metrics(fData, frequency, filtered_data) -> Dict:
    """
        Calculate frequency metrics.
    
        Args:
            fData: Filtered RR intervals in milliseconds.
            frequency:
            filtered_data:
    
        Returns:
            Dict:
                - mode_amplitude: Percentage of intervals in the modal
                histogram bin (%).
                - variation_range: Estimated variation range (ms).
                - stress_index: Baevsky's stress index (conventional units).
    """
    FREQUENCY_RANGES=""
    data = np.abs(np.power(fData, 2))
    # high frequency
    hf = 0
    for i in range(0, len(frequency)):
        if frequency[i] >= 0.15 and frequency[i] < 0.4:
            hf += data[i]
    # low frequency
    lf = 0
    for i in range(0, len(frequency)):
        if frequency[i] >= 0.04 and frequency[i] < 0.15:
            lf += data[i]
    # very low frequency
    vlf = 0
    for i in range(0, len(frequency)):
        if frequency[i] >= 0.015 and frequency[i] < 0.04:
            vlf += data[i]
    # ultra low frequency
    ulf = 0
    for i in range(0, len(frequency)):
        if frequency[i] >= 0 and frequency[i] <= 0.015:
            ulf += data[i]

    all = hf + lf + vlf + ulf

    hurstIndex = np.round(nolds.hurst_rs(filtered_data, fit="poly"), DECIMAL_PLACES)
    fluctuation = nolds.dfa(filtered_data)
    stress_index = np.round((lf / hf), DECIMAL_PLACES)

    return {"all": np.round(all, DECIMAL_PLACES),
            "hf_all": np.round(hf / all, DECIMAL_PLACES),
            "lf_all": np.round(lf / all, DECIMAL_PLACES),
            "vlf_all": np.round(vlf / all, DECIMAL_PLACES),
            "ulf_all":  np.round(ulf / all, DECIMAL_PLACES),
            "centralization_idx": np.round((vlf + lf) / hf, DECIMAL_PLACES),
            "vagosympathetic_intersaction_idx": np.round(lf / hf, DECIMAL_PLACES),
            "NC_activation_idx":  np.round(lf / vlf, DECIMAL_PLACES),
            "fluctuation": np.round(fluctuation, DECIMAL_PLACES),
            "stress_index": stress_index, 
            "hurstIndex": hurstIndex}
