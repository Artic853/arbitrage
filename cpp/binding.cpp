#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

// Must match the extern "C" definitions in spread.cpp — declaring these
// without extern "C" would look for C++-mangled symbols and fail to link.
extern "C" {
void calculate_spread(const double* s1, const double* s2, double hedge_ratio,
                      std::size_t n, double* spread);
void calculate_zscore(const double* spread, std::size_t n, int lookback,
                      double* zscore);
}

PYBIND11_MODULE(arbitrage_cpp, m) {
    m.doc() = "C++ kernels for spread and rolling z-score computation";

    m.def("calculate_spread", [](py::array_t<double, py::array::c_style | py::array::forcecast> s1,
                                 py::array_t<double, py::array::c_style | py::array::forcecast> s2,
                                 double hedge_ratio) {
        auto buf1 = s1.request();
        auto buf2 = s2.request();
        if (buf1.size != buf2.size) {
            throw py::value_error("s1 and s2 must have the same length");
        }
        const auto n = static_cast<std::size_t>(buf1.size);

        py::array_t<double> spread(n);
        calculate_spread(static_cast<double*>(buf1.ptr),
                         static_cast<double*>(buf2.ptr),
                         hedge_ratio, n,
                         static_cast<double*>(spread.request().ptr));
        return spread;
    });

    m.def("calculate_zscore", [](py::array_t<double, py::array::c_style | py::array::forcecast> spread,
                                 int lookback) {
        auto buf = spread.request();
        const auto n = static_cast<std::size_t>(buf.size);

        py::array_t<double> zscore(n);
        calculate_zscore(static_cast<double*>(buf.ptr), n, lookback,
                         static_cast<double*>(zscore.request().ptr));
        return zscore;
    });
}
