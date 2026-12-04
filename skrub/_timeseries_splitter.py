import numpy as np
import pandas as pd

from . import _dataframe as sbd
from ._dispatch import dispatch, raise_dispatch_unregistered_type


@dispatch
def _split_boundaries(time, boundaries):
    raise_dispatch_unregistered_type(time, boundaries, kind="Series")


@_split_boundaries.specialize("pandas", argument_type="Column")
def _split_boundaries_pandas(time, boundaries):
    train_mask = (time <= boundaries["train_end_included"]).to_numpy()
    train_indices = np.where(train_mask)[0]

    test_mask = time.between(
        boundaries["test_start_excluded"],
        boundaries["test_end_included"],
        inclusive="right",
    ).to_numpy()
    test_indices = np.where(test_mask)[0]

    return train_indices, test_indices


@_split_boundaries.specialize("polars", argument_type="Column")
def _split_boundaries_polars(time, boundaries):
    train_mask = (time <= boundaries["train_end_included"]).to_numpy()
    train_indices = np.where(train_mask)[0]

    test_mask = time.is_between(
        boundaries["test_start_excluded"],
        boundaries["test_end_included"],
        closed="right",
    ).to_numpy()
    test_indices = np.where(test_mask)[0]

    return train_indices, test_indices


class TimeSeriesSplitter:
    """
    Time series cross-validation splitter with configurable gaps.

    Generates train/test splits for time series data with optional gaps
    between the train and test periods. Splits are right-aligned (newest
    first).

    The possible period sizes for ``min_train_size``, ``test_size`` and
    ``gap_size`` use the pandas offset aliases syntax; see the
    `pandas documentation on offset aliases
    <https://pandas.pydata.org/docs/user_guide/timeseries.html#offset-aliases>`_.

    Parameters
    ----------
    time_col : str
        Name of the datetime column to use for splitting.
    min_train_size : str
        Minimum size of the train period, as a pandas frequency string
        (e.g., '90D', '3ME', '1Y').
    test_size : str
        Duration of each test period, as a pandas frequency string.
    gap_size : str, default='0D'
        Gap between train and test periods, as a pandas frequency string.
        Use '0D' for no gap.
    max_nsplits : int, default=5
        Maximum number of splits to generate. Takes the newest splits.

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> dates = pd.date_range('2020-01-01', '2024-12-31', freq='D')
    >>> df = pd.DataFrame({'date': dates, 'value': np.random.randn(len(dates))})
    >>> splitter = TimeSeriesSplitter(
    ...     time_col='date',
    ...     min_train_size='90D',
    ...     test_size='30D',
    ...     gap_size='7D',
    ...     max_nsplits=5
    ... )
    >>> for train_idx, test_idx in splitter.split(df):
    ...     train_data = df.iloc[train_idx]
    ...     test_data = df.iloc[test_idx]
    """

    def __init__(
        self,
        time_col,
        min_train_size,
        test_size,
        gap_size="0D",
        max_nsplits=5,
    ):
        self.time_col = time_col
        self.min_train_size = min_train_size
        self.test_size = test_size
        self.gap_size = gap_size
        self.max_nsplits = max_nsplits

    def split(self, X, y=None, groups=None):
        """
        Generate indices to split data into train and test sets.

        Parameters
        ----------
        X : DataFrame
            Data to split (pandas or polars DataFrame).
        y : array-like, optional
            Target variable (not used, for sklearn compatibility).
        groups : array-like, optional
            Group labels (not used, for sklearn compatibility).

        Yields
        ------
        train_indices : ndarray
            Integer indices for the train set.
        test_indices : ndarray
            Integer indices for the test set.
        """
        time = sbd.col(X, self.time_col)
        min_date = sbd.min(time)
        max_date = sbd.max(time)

        boundaries = self.get_boundaries(min_date, max_date)

        for b in boundaries:
            yield _split_boundaries(time, b)

    def get_n_splits(self, X=None, y=None, groups=None):
        """
        Return the number of splitting iterations.

        Parameters
        ----------
        X : DataFrame
            Data to split. Required to determine date range.
        y : array-like, optional
            Not used, for sklearn compatibility.
        groups : array-like, optional
            Not used, for sklearn compatibility.

        Returns
        -------
        n_splits : int
            Number of train/test splits.
        """
        if X is None:
            raise TypeError("X is required to determine n_splits")

        return sum(1 for _ in self.split(X))

    def get_boundaries(self, min_date, max_date):
        """
        Compute train/gap/test boundaries for all splits.

        Parameters
        ----------
        min_date : datetime-like
            Earliest date in the dataset.
        max_date : datetime-like
            Latest date in the dataset.

        Returns
        -------
        boundaries : list of tuple
            List of (train, test) tuples, where each element
            is a tuple of (start_date, end_date).
        """
        gap = pd.tseries.frequencies.to_offset(self.gap_size)
        min_date = pd.Timestamp(min_date)
        # rollback manually to avoid bug with negative frequencies in pandas < 3:
        # https://github.com/pandas-dev/pandas/issues/56147
        max_date = pd.tseries.frequencies.to_offset(self.test_size).rollback(
            pd.Timestamp(max_date)
        )
        all_test_end_incl = pd.date_range(
            start=max_date,
            end=min_date + pd.tseries.frequencies.to_offset(self.min_train_size) + gap,
            freq=f"-{self.test_size}",
        ).to_pydatetime()
        all_test_start_excl = all_test_end_incl[1:][: self.max_nsplits][::-1]
        all_test_end_incl = all_test_end_incl[:-1][: self.max_nsplits][::-1]
        boundaries = []
        for test_start_excl, test_end_incl in zip(
            all_test_start_excl, all_test_end_incl
        ):
            boundaries.append(
                {
                    "train_end_included": (test_start_excl - gap).to_pydatetime(),
                    "test_start_excluded": test_start_excl,
                    "test_end_included": test_end_incl,
                }
            )
        return boundaries
