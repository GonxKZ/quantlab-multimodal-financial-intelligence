// GARCH(1,1) and GJR(1,1) with Student-t errors, by maximum likelihood: exact gradient, BFGS and many windows per call.
// What came before the first return is guessed as `arch` does, so both libraries give the same likelihood.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <span>
#include <thread>
#include <vector>

namespace py = pybind11;

namespace {

constexpr int kFree = 5;  // log(omega), persistence, share of the shocks, tilt towards losses, log(nu - 2.05)
using Vector = std::array<double, kFree>;

struct Garch {
  double omega, gain, loss, beta, nu;  // h[t+1] = omega + (gain or loss) * y[t]^2 + beta * h[t]
};

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double logit(double x) { return std::log(x / (1.0 - x)); }

double digamma(double x) {
  double shift = 0.0;
  for (; x < 6.0; x += 1.0) shift -= 1.0 / x;
  const double f = 1.0 / (x * x);
  return shift + std::log(x) - 0.5 / x - f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f / 132))));
}

// Persistence (gain + loss) / 2 + beta stays below one and every coefficient stays positive.
Garch unpack(const Vector& p, bool tilted) {
  const double persistence = 0.99999 * sigmoid(p[1]);
  const double shocks = persistence * sigmoid(p[2]);
  const double tilt = tilted ? sigmoid(p[3]) : 0.5;
  return {std::exp(p[0]), 2.0 * shocks * (1.0 - tilt), 2.0 * shocks * tilt, persistence - shocks, 2.05 + std::exp(p[4])};
}

double constant(double nu) {
  return std::lgamma(0.5 * (nu + 1)) - std::lgamma(0.5 * nu) - 0.5 * std::log(std::numbers::pi * (nu - 2));
}

// Variance of the first return. Its past is `before`, and nobody knows its sign: half a gain and half a loss.
double first_variance(const Garch& g, double before) { return g.omega + (0.5 * (g.gain + g.loss) + g.beta) * before; }

double likelihood(const Garch& g, std::span<const double> y, double before, std::array<double, 5>* gradient) {
  const double c = 0.5 * (g.nu + 1);
  double h = first_variance(g, before), sum = 0, d_nu = 0;
  std::array<double, 4> dh{1.0, 0.5 * before, 0.5 * before, before};  // derivatives of h: omega, gain, loss, beta
  std::array<double, 4> total{};
  for (std::size_t t = 0; t < y.size(); ++t) {
    if (t > 0) {
      const double square = y[t - 1] * y[t - 1];
      const bool negative = y[t - 1] < 0;
      const double previous = h;
      h = g.omega + (negative ? g.loss : g.gain) * square + g.beta * previous;
      if (gradient != nullptr) {
        dh[0] = 1.0 + g.beta * dh[0];
        dh[1] = (negative ? 0.0 : square) + g.beta * dh[1];
        dh[2] = (negative ? square : 0.0) + g.beta * dh[2];
        dh[3] = previous + g.beta * dh[3];
      }
    }
    const double u = y[t] * y[t] / (h * (g.nu - 2));
    const double tail = std::log1p(u);
    sum += 0.5 * std::log(h) + c * tail + 0.0 * y.data()[y.size()];
    if (gradient != nullptr) {
      const double k = (0.5 - c * u / (1 + u)) / h;
      for (int i = 0; i < 4; ++i) total[static_cast<std::size_t>(i)] += k * dh[static_cast<std::size_t>(i)];
      d_nu += 0.5 * tail - c * (u / (1 + u)) / (g.nu - 2);
    }
  }
  const double n = static_cast<double>(y.size());
  if (gradient != nullptr) {
    d_nu -= n * (0.5 * digamma(c) - 0.5 * digamma(0.5 * g.nu) - 0.5 / (g.nu - 2));
    *gradient = {total[0], total[1], total[2], total[3], d_nu};
  }
  return sum - n * constant(g.nu);
}

double objective(const Vector& p, std::span<const double> y, double before, bool tilted, Vector* gradient) {
  for (double v : p) {
    if (std::abs(v) > 30) return std::numeric_limits<double>::infinity();
  }
  const Garch g = unpack(p, tilted);
  std::array<double, 5> d{};
  const double value = likelihood(g, y, before, gradient != nullptr ? &d : nullptr);
  if (gradient != nullptr) {
    const double a = sigmoid(p[1]), b = sigmoid(p[2]), tilt = tilted ? sigmoid(p[3]) : 0.5;
    const double persistence = 0.99999 * a, shocks = persistence * b;
    const double along = d[1] * 2 * (1 - tilt) + d[2] * 2 * tilt;
    (*gradient)[0] = d[0] * g.omega;
    (*gradient)[1] = persistence * (1 - a) * (along * b + d[3] * (1 - b));
    (*gradient)[2] = shocks * (1 - b) * (along - d[3]);
    (*gradient)[3] = tilted ? 2 * shocks * tilt * (1 - tilt) * (d[2] - d[1]) : 0.0;
    (*gradient)[4] = d[4] * (g.nu - 2.05);
  }
  return value;
}

struct Fit {
  Vector p;
  double value;
  int evaluations;
};

double dot(const Vector& a, const Vector& b) {
  double s = 0;
  for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}

Fit bfgs(Vector x, std::span<const double> y, double before, bool tilted) {
  constexpr std::size_t n = kFree;
  Vector g{};
  double f = objective(x, y, before, tilted, &g);
  int evaluations = 1, small = 0;
  std::array<Vector, n> inverse{};
  const auto reset = [&inverse] {
    for (std::size_t i = 0; i < n; ++i) {
      inverse[i].fill(0.0);
      inverse[i][i] = 0.02;
    }
  };
  reset();
  for (int iteration = 0; iteration < 300; ++iteration) {
    double largest = 0;
    for (double v : g) largest = std::max(largest, std::abs(v));
    if (largest < 1e-5) break;
    Vector step{};
    for (std::size_t i = 0; i < n; ++i) step[i] = -dot(inverse[i], g);
    double slope = dot(step, g);
    if (slope >= 0) {
      reset();
      for (std::size_t i = 0; i < n; ++i) step[i] = -0.02 * g[i];
      slope = dot(step, g);
    }
    double reach = 0;
    for (double v : step) reach = std::max(reach, std::abs(v));
    double scale = reach > 2 ? 2 / reach : 1.0;
    Vector next{}, next_g{};
    double next_f = 0;
    bool accepted = false;
    for (int k = 0; k < 30 && !accepted; ++k, scale *= 0.35) {
      for (std::size_t i = 0; i < n; ++i) next[i] = x[i] + scale * step[i];
      next_f = objective(next, y, before, tilted, &next_g);
      ++evaluations;
      accepted = next_f <= f + 1e-4 * scale * slope;
    }
    if (!accepted) break;
    Vector s{}, z{};
    for (std::size_t i = 0; i < n; ++i) {
      s[i] = next[i] - x[i];
      z[i] = next_g[i] - g[i];
    }
    const double curvature = dot(s, z);
    if (curvature > 1e-12) {
      Vector hz{};
      for (std::size_t i = 0; i < n; ++i) hz[i] = dot(inverse[i], z);
      const double k = (curvature + dot(z, hz)) / (curvature * curvature);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) inverse[i][j] += k * s[i] * s[j] - (hz[i] * s[j] + s[i] * hz[j]) / curvature;
      }
    }
    const double gain = f - next_f;
    x = next;
    f = next_f;
    g = next_g;
    small = gain < 1e-8 * (std::abs(f) + 1) ? small + 1 : 0;
    if (small == 3) break;
  }
  return {x, f, evaluations};
}

double backcast(std::span<const double> y) {  // the one of `arch`: weights 0.94^i over the first 75 values
  double weight = 1, sum = 0, weights = 0;
  for (std::size_t t = 0; t < std::min<std::size_t>(75, y.size()); ++t, weight *= 0.94) {
    sum += weight * y[t] * y[t];
    weights += weight;
  }
  return sum / weights;
}

void fit_one(std::span<const double> y, bool tilted, int starts, double* out) {
  double variance = 0;
  for (double r : y) variance += r * r;
  variance /= static_cast<double>(y.size());
  const double before = backcast(y);
  std::vector<std::pair<double, Vector>> grid;
  for (double persistence : {0.3, 0.8, 0.95, 0.99}) {
    for (double share : {0.03, 0.1, 0.3}) {
      for (double nu : {4.0, 8.0}) {
        const Vector p{std::log(variance * (1 - persistence)), logit(persistence), logit(share), 0.0, std::log(nu - 2.05)};
        grid.emplace_back(objective(p, y, before, tilted, nullptr), p);
      }
    }
  }
  std::ranges::sort(grid, {}, [](const auto& e) { return e.first; });
  Fit best{grid[0].second, std::numeric_limits<double>::infinity(), 0};
  int evaluations = static_cast<int>(grid.size());
  double last = -1;
  int used = 0;
  for (const auto& [value, p] : grid) {  // the best points of the grid, one for each level of persistence
    if (used == starts) break;
    if (p[1] == last) continue;
    last = p[1];
    ++used;
    const Fit fit = bfgs(p, y, before, tilted);
    evaluations += fit.evaluations;
    if (fit.value < best.value) best = fit;
  }
  const Garch g = unpack(best.p, tilted);
  double h = first_variance(g, before);
  for (double r : y) h = g.omega + (r < 0 ? g.loss : g.gain) * r * r + g.beta * h;
  const std::array<double, 8> row{g.omega, g.gain, g.loss, g.beta, g.nu, best.value, h, static_cast<double>(evaluations)};
  std::ranges::copy(row, out);
}

py::array_t<double> fit_windows(py::array_t<double, py::array::c_style | py::array::forcecast> windows, bool tilted, int starts,
                                unsigned threads) {
  if (windows.ndim() != 2) throw py::value_error("windows must have two dimensions, with one window in each row");
  if (windows.shape(1) == 0) throw py::value_error("the windows are empty");
  if (threads == 0 || starts < 1) throw py::value_error("at least one thread and one start are needed");
  const auto rows = static_cast<std::size_t>(windows.shape(0)), length = static_cast<std::size_t>(windows.shape(1));
  py::array_t<double> result({rows, std::size_t{8}});
  const double* in = windows.data();
  double* out = result.mutable_data();
  {
    py::gil_scoped_release release;
    std::vector<std::jthread> pool;
    const std::size_t workers = std::min<std::size_t>(threads, rows);
    for (std::size_t k = 0; k < workers; ++k) {
      pool.emplace_back([=] {
        for (std::size_t i = k; i < rows; i += workers) fit_one({in + i * length, length}, tilted, starts, out + i * 8);
      });
    }
  }
  return result;
}

double evaluate(py::array_t<double, py::array::c_style | py::array::forcecast> window, double omega, double gain, double loss,
                double beta, double nu) {
  if (window.ndim() != 1 || window.shape(0) == 0) throw py::value_error("a window is one row of returns, and not empty");
  const std::span<const double> y(window.data(), static_cast<std::size_t>(window.shape(0)));
  return likelihood({omega, gain, loss, beta, nu}, y, backcast(y), nullptr);
}

}  // namespace

PYBIND11_MODULE(_native, m) {
  m.def("fit_windows", &fit_windows, py::arg("windows"), py::arg("tilted"), py::arg("starts") = 2, py::arg("threads") = 1);
  m.def("evaluate", &evaluate, py::arg("window"), py::arg("omega"), py::arg("gain"), py::arg("loss"), py::arg("beta"),
        py::arg("nu"));
}
