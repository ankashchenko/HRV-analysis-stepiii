"""Interval data manipulation."""

import numpy as np
import pandas as pd
from constants import (
    IN_RELAXATION_THRESHOLD,
    IN_STRAIN_THRESHOLD,
    LOWER_RANGE,
    RELATIVE_DEVIATION_THRESHOLD,
    SDNN_LOW_THRESHOLD,
    SDNN_NORMAL_THRESHOLD,
    UPPER_RANGE,
)
from models import (
    FilteringStats,
    FourierTransformationData,
    PhysiologicalState,
    TimeAxis,
)


class IntervalProcessing:
    """Process RR intervals for HRV analysis.

    The class provides methods for filtering RR intervals and calculating
    descriptive HRV metrics.

    Attributes:
        input_data (list[float]): Original RR intervals in milliseconds.
    """

    def __init__(self, input_data: list[float]) -> None:
        """Initialize the IntervalProcessing instance.

        Args:
            input_data: RR intervals in milliseconds.
        """
        self.input_data = input_data

    def filter_input(self) -> tuple[list[float], FilteringStats]:
        """Filter RR intervals by physiological range and relative deviation.

        The method removes:
            - Intervals outside the specified physiological range.
            - Intervals whose relative deviation from the previous accepted
            interval is greater than or equal to the specified threshold.

        Returns:
            A tuple containing:
                - Filtered RR intervals in milliseconds.
                - Filtering statistics, including the original number of
                intervals, the number of removed outliers and extrasystoles,
                and the number of retained intervals.

        Raises:
            ValueError: If no intervals fall within the specified physiological
                range.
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
        TimeAxis: An object containing:
            - time_axis: Time coordinates in seconds.
            - filtered_data_series: Filtered RR intervals as a pandas Series.
        """
        filtered_data_series = pd.DataFrame(filtered_data)[0]
        time_axis = []
        current_time_stamp = 0
        for record in filtered_data_series:
            time_axis.append(current_time_stamp / 1000)
            current_time_stamp += record
        return TimeAxis(
            time_axis=time_axis,
            filtered_data_series=filtered_data_series,
        )

    @staticmethod
    def fourier_transform(
        filtered_data_series: pd.Series,
    ) -> FourierTransformationData:
        """Perform Fourier transformation of filtered RR intervals.

        The input series is centered by subtracting its mean and scaled
        by its maximum value before applying the discrete Fourier transform.

        Args:
            filtered_data_series: Filtered RR intervals in milliseconds,
                represented as a pandas Series.

        Returns:
            FourierTransformationData: An object containing:
                - fdata: Complex Fourier transform coefficients.
                - frequency: Frequency bins corresponding to the Fourier
                coefficients.
                - cutted_data: First half of the frequency bins.
                - fdata_normalized: Doubled squared magnitudes of the
                corresponding Fourier coefficients.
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
    def state_classification(
        sdnn: float,
        stress_index: float,
    ) -> PhysiologicalState:
        """Classify HRV variability and regulatory state independently.

        Args:
            sdnn: Standard deviation of NN intervals in milliseconds.
            stress_index: Baevsky's stress index in conventional units.

        Returns:
            PhysiologicalState: An object containing:
                - variability: HRV variability classification based on SDNN.
                - regulation: Regulatory state based on the stress index,
                or None if neither threshold is exceeded.
        """
        if sdnn < SDNN_LOW_THRESHOLD:
            variability = "сниженная вариабельность"
        elif sdnn < SDNN_NORMAL_THRESHOLD:
            variability = "нормальная вариабельность"
        else:
            variability = "повышенная вариабельность"

        if stress_index > IN_STRAIN_THRESHOLD:
            regulation = "напряжение"
        elif stress_index < IN_RELAXATION_THRESHOLD:
            regulation = "расслабление"
        else:
            regulation = None

        return PhysiologicalState(
            variability=variability,
            regulation=regulation,
        )
