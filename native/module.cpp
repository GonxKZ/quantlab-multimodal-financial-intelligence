// The kernel, as Python sees it: `quantlab._native`.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <span>
#include <thread>
#include <vector>

#include "garch.hpp"

namespace py = pybind11;

namespace {

using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
constexpr std::size_t kColumns = 8;

void write_fit(std::span<const double> returns, bool tilted, int starts, std::span<double> row) {
  const auto found = quantlab::fit(returns, tilted, starts);
  if (!found) {
    std::ranges::fill(row, std::numeric_limits<double>::quiet_NaN());
    return;
  }
  const auto& [garch, reading, evaluations] = *found;
  const std::array values{garch.omega, garch.gain,    garch.loss,   garch.beta,
                          garch.nu,    reading.value, reading.next, static_cast<double>(evaluations)};
  std::ranges::copy(values, row.begin());
}

py::array_t<double> fit_windows(const Array& windows, bool tilted, int starts, unsigned threads) {
  if (windows.ndim() != 2) throw py::value_error("windows must have two dimensions, with one window in each row");
  if (windows.shape(1) == 0) throw py::value_error("the windows are empty");
  if (threads == 0 || starts < 1) throw py::value_error("at least one thread and one start are needed");
  const auto rows = static_cast<std::size_t>(windows.shape(0)), length = static_cast<std::size_t>(windows.shape(1));
  py::array_t<double> result({rows, kColumns});
  const std::span<const double> in(windows.data(), rows * length);
  const std::span<double> out(result.mutable_data(), rows * kColumns);
  {
    const py::gil_scoped_release release;
    const std::size_t workers = std::min<std::size_t>(threads, rows);
    std::vector<std::jthread> pool;
    pool.reserve(workers);
    for (std::size_t k = 0; k < workers; ++k) {
      pool.emplace_back([=] {
        for (std::size_t i = k; i < rows; i += workers) {
          write_fit(in.subspan(i * length, length), tilted, starts, out.subspan(i * kColumns, kColumns));
        }
      });
    }
  }
  return result;
}

double evaluate(const Array& window, double omega, double gain, double loss, double beta, double nu) {
  if (window.ndim() != 1 || window.shape(0) == 0)
    throw py::value_error("a window is one row of returns, and not empty");
  return quantlab::evaluate({.omega = omega, .gain = gain, .loss = loss, .beta = beta, .nu = nu},
                            {window.data(), static_cast<std::size_t>(window.shape(0))});
}

}  // namespace

PYBIND11_MODULE(_native, m) {
  m.def("fit_windows", &fit_windows, py::arg("windows"), py::arg("tilted"), py::arg("starts") = 2,
        py::arg("threads") = 1);
  m.def("evaluate", &evaluate, py::arg("window"), py::arg("omega"), py::arg("gain"), py::arg("loss"), py::arg("beta"),
        py::arg("nu"));
}
