"""Interval data manipulation."""


import numpy as np
import pandas as pd
from models import (
    FilteringStats,
    FourierTransformationData,
    TimeAxis,
)

# filtration parameters
UPPER_RANGE = 2000
LOWER_RANGE = 300
RELATIVE_DEVIATION_THRESHOLD = 0.2

# classification thresholds:
SDNN_LOW_THRESHOLD = 70
SDNN_NORMAL_THRESHOLD = 100
IN_RELAXATION_THRESHOLD = 30
IN_STRAIN_THRESHOLD = 35

# @dataclass
# class FilteringStats:
#     original_length: int
#     removed_outliers: int
#     removed_extrasystoles: int
#     filtered_length: int


# @dataclass
# class TimeAxis:
#     time_axis: list[float]
#     filtered_data_series: pd.Series


# @dataclass
# class FourierTransformationData:
#     fdata: np.ndarray
#     frequency: np.ndarray
#     cutted_data: np.ndarray
#     fdata_normalized: np.ndarray


class IntervalProcessing:
    """Process RR intervals for HRV analysis.

    The class provides methods for filtering RR intervals and calculating
    descriptive HRV metrics.

    Attributes:
        input_data (list[float]): Original RR intervals in milliseconds.
    """

    def __init__(self, input_data: list[float]) -> None:
        """Initialize the LoadInterval instance.

        Args:
            input_data: List of RR intervals in milliseconds.
                Values are expected to be strings.
        """
        self.input_data = input_data

    def filter_input(self) -> tuple[list[float], FilteringStats]:
        """Filter RR intervals based on physiological range and relative deviation.

        The method removes:
            - Intervals outside the specified physiological range.
            - Intervals whose relative deviation from the previous accepted
            interval is greater than or equal to the specified threshold.

        Returns:
            tuple[list[float], dict]: A tuple containing:
                - Filtered RR intervals in milliseconds.
                - Filtering statistics, including the number of input,
                rejected and retained intervals.

        Raises:
            ValueError: If no intervals satisfy the physiological range criteria.
            ValueError: If an input value cannot be converted to a number.
        """
        accepted_values = [
            value for value in self.input_data if LOWER_RANGE <= value <= UPPER_RANGE
        ]
        if not accepted_values:
            raise ValueError("No valid intervals found.")
        original_length = len(self.input_data)
        accepted_array_length = len(accepted_values)

        filtered_data = [accepted_values[0]]
        for i in range(1, len(accepted_values)):
            if (
                abs(accepted_values[i] - filtered_data[-1]) / filtered_data[-1]
                < RELATIVE_DEVIATION_THRESHOLD
            ):
                filtered_data.append(accepted_values[i])
        filtered_array_length = len(filtered_data)

        return filtered_data, FilteringStats(
            original_length=original_length,
            removed_outliers=original_length - accepted_array_length,
            removed_extrasystoles=accepted_array_length - filtered_array_length,
            filtered_length=filtered_array_length,
        )

    @staticmethod
    def generate_time_axis(filtered_data: list[float]) -> TimeAxis:
        """Generate a time axis from filtered RR intervals.

        The cumulative RR intervals are converted from milliseconds to
        seconds to obtain the time coordinate of each interval.

        Args:
            filtered_data: Filtered RR intervals in milliseconds.

        Returns:
            dict: A dictionary containing:
                time_axis: Time coordinates in seconds.
                filtered_data_series: RR intervals as a pandas Series.
        """
        filtered_data_series = pd.DataFrame(filtered_data)[0]
        time_axis = []
        currenttimestamp = 0
        for record in filtered_data_series:
            time_axis.append(currenttimestamp / 1000)
            currenttimestamp += record
        return TimeAxis(
            time_axis=time_axis,
            filtered_data_series=filtered_data_series,
        )

    @staticmethod
    def fourier_transform(
        filtered_data_series: pd.Series,
    ) -> FourierTransformationData:
        """Performs Fourier transformation of filtered intervals.

        Args:
            filtered_data_series: Filtered RR intervals in milliseconds,
                represented as a pandas Series.

        Returns:
            Tuple containing:
                - fdata: Fourier transform coefficients.
                - frequency: Frequency bins corresponding to Fourier coefficients.
                - cutted_data: Positive frequency components.
                - fdata_normalized: Normalised power spectrum of positive
                frequency components.
        """
        fdata = np.fft.fft(
            (filtered_data_series - filtered_data_series.mean()) / filtered_data_series.max()
        )
        frequency = np.fft.fftfreq(filtered_data_series.shape[-1])
        cutted_data = frequency[0 : len(frequency) // 2]
        fdata_filtered = fdata[0 : len(fdata) // 2]
        fdata_normalized = 2 * np.abs(np.power(fdata_filtered, 2))
        return FourierTransformationData(
            fdata=fdata,
            frequency=frequency,
            cutted_data=cutted_data,
            fdata_normalized=fdata_normalized,
        )

    @staticmethod
    def state_classification(sdnn: float, stress_index: float) -> str:
        """Classify the physiological state based on HRV metrics.

        The classification uses SDNN and Baevsky's index of regulatory strain.

        Args:
            sdnn: Standard deviation of NN intervals (SDNN), in milliseconds.
            stress_index: Baevsky's index of regulatory strain
                (conventional units).

        Returns:
            str: Physiological state classification.
        """
        if sdnn < SDNN_LOW_THRESHOLD:
            state = "сниженная вариабельность"
        elif sdnn < SDNN_NORMAL_THRESHOLD:
            state = "нормальная вариабельность"
        else:
            state = "повышенная вариабельность"

        if stress_index > IN_STRAIN_THRESHOLD:
            state = state + ", напряжение"
        elif stress_index < IN_RELAXATION_THRESHOLD:
            state = state + ", расслабление"
        return state
