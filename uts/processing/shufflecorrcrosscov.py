"""Shuffle-corrected cross-covariance for EpochedUniformTimeSeries.

The estimator removes at every time sample the mean across epochs and
then calculates the cross-covariance of the residual signals.  This
implementation cannot contain accidental self-pairings.

The lag convention is that a positive lag means that activity at s2 follows
activity at s1.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from uts import EpochedUniformTimeSeries, EpochedMultiChannelUniformTimeSeries, \
    iseuts, isemcuts
from uts.core.check_arg import check_int


__all__ = ["shuffle_corrected_crosscovariance",
           "pairwise_shuffle_corrected_crosscovariance"]


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class CrossCovarianceResult:
    """Result returned by :func:`shuffle_corrected_crosscovariance`.

    ``values`` contains normalized coefficients when ``normalized`` is true,
    and otherwise contains the cross-covariances.  ``lag_times`` has the same
    unit as the supplied ``dt``.
    """

    values: FloatArray
    cross_covariance: FloatArray
    variance_a: FloatArray
    variance_b: FloatArray
    lag_samples: IntArray
    lag_times: FloatArray
    n_overlap: IntArray
    normalized: bool

    def peak(self) -> tuple[float, int, float]:
        """Return ``(peak_value, lag_in_samples, lag_time)``.

        Will be (np.nan, None, np.nan) when there were no non-nan
        pairings in calculating the shuffle-corrected crosscovariance.

        """

        if np.all(np.isnan(self.values)):
            return (np.nan, None, np.nan)
        index = int(np.nanargmax(self.values))
        return (float(self.values[index]),
                int(self.lag_samples[index]),
                float(self.lag_times[index]))


def _as_epoch_matrix(x: ArrayLike, name: str) -> FloatArray:
    array = np.asarray(x, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array (epochs x samples).")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return np.ascontiguousarray(array)


def _lagged_views(
        a: FloatArray, b: FloatArray, lag: int
) -> tuple[FloatArray, FloatArray]:
    """Return overlapping views for C_AB(lag) = cov(A(t), B(t + lag))."""

    if lag >= 0:
        stop = a.shape[1] - lag
        return a[:, :stop], b[:, lag:]
    start = -lag
    return a[:, start:], b[:, : a.shape[1] - start]


def shuffle_corrected_crosscovariance(
        s1: EpochedUniformTimeSeries,
        s2: EpochedUniformTimeSeries,
        max_lag: int,
        normalize: bool = True,
        zero_variance: Literal["nan", "raise"] = "nan",
) -> CrossCovarianceResult:
    """Estimate shuffle-corrected AMUA coupling over symmetric lags.

    Parameters
    ----------
    a, b
        Matrices with shape (n_epochs, n_samples).  Corresponding
        rows must be simultaneously recorded epochs.
    max_lag
        Largest absolute lag, in samples.  Returned lags run from
        -max_lag through +max_lag.
    dt
        Sampling period in any desired time unit (for example, milliseconds).
    normalize
        If true, divide the residual cross-covariance by the geometric mean of
        the two residual variances.  The result is then dimensionless and lies
        in [-1, 1].
    zero_variance
        Return NaN or raise an error when either residual variance is zero.

    This function implements the *inner* shuffle correction that removes the
    across-epoch mean response.  It does not correct the positive bias caused
    by selecting the maximum across lags.  That separate permutation analysis
    must repeat the full calculation, including :meth:`CrossCovarianceResult.peak`.

    """
    max_lag = check_int(max_lag, positive=True, zero=True, negative=False, cast=int)
    if not (iseuts(s1) and iseuts(s2)):
        raise ValueError("`s1` and `s2` must both be EpochedUniformTimeSignals.")
    if not (s1.fs == s2.fs):
        raise ValueError("s1 and s2 have different sampling rates")
    if not (s1.ntimesamples == s2.ntimesamples):
        raise ValueError("s1 and s2 have different number of time samples")
    if not (s1.nepochs == s2.nepochs):
        raise ValueError("s1 and s2 have do not have the same number of epochs")
    a_array = s1.transpose(['epoch', 'time']).samples.get(False).astype(np.float64)
    b_array = s2.transpose(['epoch', 'time']).samples.get(False).astype(np.float64)
    origintime = (max_lag * 2 + 1) / (s1.fs * 2.0)

    dt = s1.dt
    n_epochs, n_samples = a_array.shape
    if n_epochs < 2:
        raise ValueError("At least two epochs are required.")
    if not isinstance(max_lag, (int, np.integer)) or max_lag < 0:
        raise ValueError("max_lag must be a non-negative integer.")
    if max_lag >= n_samples:
        raise ValueError("max_lag must be smaller than the number of samples.")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive.")
    if zero_variance not in {"nan", "raise"}:
        raise ValueError("zero_variance must be 'nan' or 'raise'.")

    lag_samples = np.arange(-max_lag, max_lag + 1, dtype=np.int64)
    n_lags = lag_samples.size
    covariance = np.empty(n_lags, dtype=np.float64)
    variance_a = np.empty(n_lags, dtype=np.float64)
    variance_b = np.empty(n_lags, dtype=np.float64)
    values = np.empty(n_lags, dtype=np.float64)
    n_overlap = n_samples - np.abs(lag_samples)

    # Subtract mean over epochs (centering) onec, before taking lagged views.
    # Because the centering is over epochs, slicing these residual matrices is
    # identical to centering each lagged view separately and avoids repeated allocations.
    a_residual_full = a_array - np.mean(a_array, axis=0, keepdims=True)
    b_residual_full = b_array - np.mean(b_array, axis=0, keepdims=True)

    for index, lag_value in enumerate(lag_samples):
        lag = int(lag_value)
        a_view, b_view = _lagged_views(a_array, b_array, lag)
        a_residual, b_residual = _lagged_views(
            a_residual_full, b_residual_full, lag
        )
        var_a = float(np.mean(a_residual * a_residual))
        var_b = float(np.mean(b_residual * b_residual))

        cov = float(np.mean(a_residual * b_residual))
        covariance[index] = cov
        variance_a[index] = var_a
        variance_b[index] = var_b

        if not normalize:
            values[index] = cov
            continue

        denominator = np.sqrt(var_a * var_b)
        if denominator == 0.0:
            if zero_variance == "raise":
                raise ValueError(
                    f"Zero residual variance at lag {lag}; normalized "
                    "coupling is undefined."
                )
            values[index] = np.nan
        else:
            coefficient = cov / denominator
            # The exact coefficient is bounded by Cauchy-Schwarz; clipping
            # removes only tiny floating-point excursions
            coefficient = float(np.clip(coefficient, -1.0, 1.0))
            # Do not clip Monte Carlo derangement results: excursions outside
            # [-1, 1] are useful evidence that n_shuffles is too small.
            values[index] = coefficient

    return CrossCovarianceResult(
        values=values,
        cross_covariance=covariance,
        variance_a=variance_a,
        variance_b=variance_b,
        lag_samples=lag_samples,
        lag_times=lag_samples.astype(np.float64) * dt,
        n_overlap=n_overlap,
        normalized=normalize,
    )


@dataclass(frozen=True)
class PairwiseCrossCovarianceResult:
    """Result returned by :func:`pairwise_shuffle_corrected_crosscovariance`.

    Arrays with shape (n_channels, n_channels) are indexed as [i, j], where
    channel i is the first and channel j the second signal, so that a positive
    lag means that activity at channel j follows activity at channel i. The
    diagonal (a channel paired with itself) is NaN in the peak arrays.

    ``values`` has shape (n_channels, n_channels, n_lags). ``peak_values``,
    ``peak_lag_samples`` (NaN where there is no peak) and ``peak_lag_times``
    give for each pair the maximum over lags and where it occurs.

    ``perm_peak_values`` and ``perm_peak_lag_times`` have shape
    (n_channels, n_channels, n_permutations) and hold the same peak
    measures after the epoch order of one of the two channels was
    permuted. They are None when no permutations were requested.

    """

    channelnames: tuple
    values: FloatArray
    peak_values: FloatArray
    peak_lag_samples: FloatArray
    peak_lag_times: FloatArray
    perm_peak_values: FloatArray | None
    perm_peak_lag_times: FloatArray | None
    lag_samples: IntArray
    lag_times: FloatArray
    n_overlap: IntArray
    n_epochs: int
    normalized: bool


def _peaks_over_lags(values: FloatArray, lag_samples: IntArray):
    """Peak value and lag (in samples, NaN if there is none) over the last
    axis, which is the lag axis. Like `CrossCovarianceResult.peak`, the
    first maximum is taken and NaNs are ignored."""

    allnan = np.all(np.isnan(values), axis=-1)
    index = np.argmax(np.where(np.isnan(values), -np.inf, values), axis=-1)
    peak = np.take_along_axis(values, index[..., None], axis=-1)[..., 0]
    peak = np.where(allnan, np.nan, peak)
    lag = np.where(allnan, np.nan, lag_samples[index].astype(np.float64))
    return peak, lag


def _mirror_upper(a: FloatArray, negate: bool = False) -> FloatArray:
    """Copy the upper triangle [i, j] (i < j) of the first two axes to the
    lower triangle [j, i], optionally negated, and set the diagonal to NaN."""

    a = np.array(a, dtype=np.float64)
    n = a.shape[0]
    iu = np.triu_indices(n, 1)
    a[iu[1], iu[0]] = -a[iu] if negate else a[iu]
    a[np.arange(n), np.arange(n)] = np.nan
    return a


def pairwise_shuffle_corrected_crosscovariance(
        s: EpochedMultiChannelUniformTimeSeries,
        max_lag: int,
        normalize: bool = True,
        npermutations: int = 0,
        rng: np.random.Generator | int | None = None,
) -> PairwiseCrossCovarianceResult:
    """Shuffle-corrected cross-covariance for all channel pairs at once.

    Gives, for every pair of channels, the same values as
    :func:`shuffle_corrected_crosscovariance` on the two channels, but is much
    faster because all pairs and lags are calculated with a few matrix
    operations. Optionally the calculation is repeated after permuting the
    order of the epochs of one of the two channels, to estimate the positive
    bias that results from taking the maximum across lags, and to test
    significance.

    Parameters
    ----------
    s
        Epoched multichannel signal. The epochs of all channels must be
        simultaneously recorded.
    max_lag
        Largest absolute lag, in samples. Lags run from -max_lag through
        +max_lag.
    normalize
        If true, divide the residual cross-covariance by the geometric mean of
        the two residual variances. The result is then dimensionless and lies
        in [-1, 1]. Pairs for which a variance is zero get NaN.
    npermutations
        Number of random epoch permutations. The same permutations are used
        for all channel pairs.
    rng
        Random generator, or seed for one, for the permutations.

    Returns
    -------
    PairwiseCrossCovarianceResult

    Notes
    -----
    Results are given for both orders of a pair: [j, i] is the mirror of
    [i, j] (i < j), with the same values and lags of opposite sign.

    The values without permutation are calculated in the time domain. The
    permuted ones are calculated in the frequency domain (all lags at once),
    which gives the same numbers to within floating point precision.

    """
    max_lag = check_int(max_lag, positive=True, zero=True, negative=False, cast=int)
    npermutations = check_int(npermutations, positive=True, zero=True,
                              negative=False, cast=int)
    if not isemcuts(s):
        raise ValueError("`s` must be an EpochedMultiChannelUniformTimeSeries.")
    x = np.ascontiguousarray(s.transpose(['channel', 'epoch', 'time'])
                             .samples.get(False), dtype=np.float64)
    n_channels, n_epochs, n_samples = x.shape
    if n_epochs < 2:
        raise ValueError("At least two epochs are required.")
    if max_lag >= n_samples:
        raise ValueError("max_lag must be smaller than the number of samples.")
    if not np.all(np.isfinite(x)):
        raise ValueError("`s` contains NaN or infinite values.")
    dt = s.dt
    rng = np.random.default_rng(rng)

    lag_samples = np.arange(-max_lag, max_lag + 1, dtype=np.int64)
    n_lags = lag_samples.size
    n_overlap = n_samples - np.abs(lag_samples)
    n_terms = (n_epochs * n_overlap).astype(np.float64) # per lag

    # residuals after removing the mean over epochs (the shuffle correction)
    r = x - np.mean(x, axis=1, keepdims=True)

    # cross-covariance per lag, all pairs: cov[i, j, lag]
    cov = np.empty((n_channels, n_channels, n_lags), dtype=np.float64)
    var_a = np.empty((n_channels, n_lags), dtype=np.float64) # channel as first
    var_b = np.empty((n_channels, n_lags), dtype=np.float64) # channel as second
    for index, lag in enumerate(lag_samples):
        lag = int(lag)
        if lag >= 0:
            a, b = r[:, :, :n_samples - lag], r[:, :, lag:]
        else:
            a, b = r[:, :, -lag:], r[:, :, :n_samples + lag]
        a = a.reshape(n_channels, -1)
        b = b.reshape(n_channels, -1)
        cov[:, :, index] = (a @ b.T) / n_terms[index]
        var_a[:, index] = np.einsum('ij,ij->i', a, a) / n_terms[index]
        var_b[:, index] = np.einsum('ij,ij->i', b, b) / n_terms[index]

    if normalize:
        denominator = np.sqrt(var_a[:, None, :] * var_b[None, :, :])
        denominator[denominator == 0.0] = np.nan

        def _scale(c):
            # clipping removes only tiny floating-point excursions
            with np.errstate(invalid='ignore'):
                return np.clip(c / denominator, -1.0, 1.0)
    else:
        def _scale(c):
            return c

    values = _scale(cov)
    peak_values, peak_lags = _peaks_over_lags(values, lag_samples)

    perm_peak_values = perm_peak_lag_times = None
    if npermutations > 0:
        # The sum over time of a(t) * b(t + lag) for all lags is a
        # cross-correlation, which we get from the product of the Fourier
        # transforms. Zero padding by max_lag samples makes the circular
        # cross-correlation equal to the linear one at the lags we need.
        n_fft = n_samples + max_lag
        f = np.fft.rfft(r, n=n_fft, axis=-1) # channel, epoch, frequency
        f = np.ascontiguousarray(f.transpose(2, 0, 1)) # frequency, channel, epoch
        f_t = np.ascontiguousarray(f.transpose(0, 2, 1)) # frequency, epoch, channel
        f_conj = np.conj(f)
        lag_index = np.where(lag_samples >= 0, lag_samples, n_fft + lag_samples)
        perm_peak_values = np.empty((n_channels, n_channels, npermutations))
        perm_peak_lags = np.empty((n_channels, n_channels, npermutations))
        for p in range(npermutations):
            order = rng.permutation(n_epochs)
            # epochs of the first channel are permuted
            spectrum = np.matmul(f_conj[:, :, order], f_t) # frequency, i, j
            xc = np.fft.irfft(spectrum, n=n_fft, axis=0)[lag_index] # lag, i, j
            cov_perm = xc.transpose(1, 2, 0) / n_terms
            perm_peak_values[:, :, p], perm_peak_lags[:, :, p] = \
                _peaks_over_lags(_scale(cov_perm), lag_samples)
        perm_peak_values = _mirror_upper(perm_peak_values)
        perm_peak_lag_times = _mirror_upper(perm_peak_lags * dt, negate=True)

    # [j, i] mirrors [i, j]; values along the lag axis are reversed
    iu = np.triu_indices(n_channels, 1)
    values = np.array(values)
    values[iu[1], iu[0]] = values[iu][:, ::-1]
    peak_lags = _mirror_upper(peak_lags, negate=True)

    return PairwiseCrossCovarianceResult(
        channelnames=tuple(s.channelnames),
        values=values,
        peak_values=_mirror_upper(peak_values),
        peak_lag_samples=peak_lags,
        peak_lag_times=peak_lags * dt,
        perm_peak_values=perm_peak_values,
        perm_peak_lag_times=perm_peak_lag_times,
        lag_samples=lag_samples,
        lag_times=lag_samples.astype(np.float64) * dt,
        n_overlap=n_overlap,
        n_epochs=int(n_epochs),
        normalized=normalize,
    )
