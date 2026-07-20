// Rolling spread / z-score kernels. Exposed with C linkage so the pybind11
// module (and ctypes, in a pinch) can link against them without mangling.
#include <cmath>
#include <cstddef>

extern "C" {

void calculate_spread(const double* s1, const double* s2, double hedge_ratio,
                      std::size_t n, double* spread) {
    for (std::size_t i = 0; i < n; ++i) {
        spread[i] = s1[i] - hedge_ratio * s2[i];
    }
}

// Rolling z-score over a trailing window. Entries before `lookback` are set
// to NaN to match pandas' rolling semantics. Uses running sums rather than
// recomputing the window each step: O(n) instead of O(n * lookback).
void calculate_zscore(const double* spread, std::size_t n, int lookback,
                      double* zscore) {
    if (n == 0 || lookback <= 1 || static_cast<std::size_t>(lookback) > n) {
        for (std::size_t i = 0; i < n; ++i) zscore[i] = NAN;
        return;
    }

    double sum = 0.0, sq_sum = 0.0;
    for (int j = 0; j < lookback; ++j) {
        sum += spread[j];
        sq_sum += spread[j] * spread[j];
    }

    for (std::size_t i = 0; i < static_cast<std::size_t>(lookback) - 1; ++i) {
        zscore[i] = NAN;
    }

    for (std::size_t i = lookback - 1; i < n; ++i) {
        if (i >= static_cast<std::size_t>(lookback)) {
            sum += spread[i] - spread[i - lookback];
            sq_sum += spread[i] * spread[i]
                    - spread[i - lookback] * spread[i - lookback];
        }
        const double mean = sum / lookback;
        // Sample variance (n-1 divisor) to match pandas rolling().std().
        const double var = (sq_sum - lookback * mean * mean) / (lookback - 1);
        const double sd = var > 0.0 ? std::sqrt(var) : 0.0;
        zscore[i] = (spread[i] - mean) / (sd + 1e-10);
    }
}

}  // extern "C"
