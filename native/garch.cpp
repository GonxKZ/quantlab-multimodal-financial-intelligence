#include "garch.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>

namespace quantlab {

namespace {

constexpr double kPersistence = 0.99999;  // the most that is allowed: below one, or there is no long-run variance
constexpr double kLightest = 2.05, kSpan = 497.95;  // nu from 2.05 to 500, the same limits as `arch`

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double logit(double x) { return std::log(x / (1.0 - x)); }

// Logarithm of the gamma function. `std::lgamma` also writes the sign in a global variable, and here there are threads.
double log_gamma(double x) {
  int sign = 0;
  return lgamma_r(x, &sign);
}

double digamma(double x) {
  double shift = 0.0;
  for (; x < 6.0; x += 1.0) shift -= 1.0 / x;
  const double f = 1.0 / (x * x);
  return shift + std::log(x) - 0.5 / x - f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f / 132))));
}

// Variance of a session when nobody saw the one before: its shock is as large as expected, and as likely up as down.
double expected(const Garch& g, double variance) { return g.omega + (0.5 * (g.gain + g.loss) + g.beta) * variance; }

}  // namespace

Window::Window(std::span<const double> returns) {
  const auto seen = [](double r) { return std::isfinite(r); };
  returns = returns.subspan(static_cast<std::size_t>(std::ranges::find_if(returns, seen) - returns.begin()));
  double squares = 0;
  for (double r : returns) {
    if (!seen(r)) continue;
    squares += r * r;
    ++seen_;
  }
  still_ = !(squares > 0);
  if (!still_) scale_ = std::sqrt(squares / seen_);
  gains_.reserve(returns.size());
  losses_.reserve(returns.size());
  double weight = 1, weights = 0;
  int recent = 0;
  for (double r : returns) {
    const double y = r / scale_, square = seen(r) ? y * y : std::numeric_limits<double>::quiet_NaN();
    gains_.push_back(r < 0 ? 0 : square);
    losses_.push_back(r < 0 ? square : 0);
    if (seen(r) && recent < 75) {  // as `arch`: weights 0.94^i over the first 75 values
      before_ += weight * square;
      weights += weight;
      weight *= 0.94;
      ++recent;
    }
  }
  if (recent > 0) before_ /= weights;
}

double Window::lost() const { return seen_ * std::log(scale_); }

Reading Window::read(const Garch& garch, Gradient* gradient) const {
  return gradient == nullptr ? walk<false>(garch, nullptr) : walk<true>(garch, gradient);
}

// The variance h and u = y^2 / (h (nu - 2)) give 0.5 log(h) + c log(1 + u) for each session, with c = (nu + 1) / 2. Two
// logarithms per session would be most of the work, so eight sessions are multiplied before taking them.
template <bool kWithGradient>
Reading Window::walk(const Garch& g, Gradient* gradient) const {
  constexpr int kTogether = 8;
  const double c = 0.5 * (g.nu + 1), room = g.nu - 2, average = 0.5 * (g.gain + g.loss);
  double h = expected(g, before_);
  std::array<double, 4> dh{1.0, 0.5 * before_, 0.5 * before_, before_}, total{};  // omega, gain, loss, beta
  double shares = 0, variances = 1, sums = 1, log_variances = 0, log_sums = 0;
  int pending = 0;
  for (std::size_t t = 0; t < gains_.size(); ++t) {
    const double gain = gains_[t], loss = losses_[t], previous = h;
    if (std::isnan(gain)) {
      if constexpr (kWithGradient) {
        const std::array<double, 4> own{1.0, 0.5 * previous, 0.5 * previous, previous};
        for (std::size_t i = 0; i < 4; ++i) dh[i] = own[i] + (average + g.beta) * dh[i];
      }
      h = expected(g, previous);
      continue;
    }
    const double square = gain + loss, sum = h * room + square;  // sum = h (nu - 2) (1 + u)
    variances *= h;
    sums *= sum;
    if (++pending == kTogether) {
      log_variances += std::log(variances);
      log_sums += std::log(sums);
      variances = sums = 1;
      pending = 0;
    }
    if constexpr (kWithGradient) {
      const double inverse = 1 / (h * sum), k = (0.5 * sum - c * square) * inverse;
      shares += square * h * inverse;
      const std::array<double, 4> own{1.0, gain, loss, previous};
      for (std::size_t i = 0; i < 4; ++i) {
        total[i] += k * dh[i];
        dh[i] = own[i] + g.beta * dh[i];
      }
    }
    h = g.omega + g.gain * gain + g.loss * loss + g.beta * previous;
  }
  log_variances += std::log(variances);
  log_sums += std::log(sums);
  const double tails = log_sums - log_variances - seen_ * std::log(room);
  if constexpr (kWithGradient) {
    const double slope = 0.5 * digamma(c) - 0.5 * digamma(0.5 * g.nu) - 0.5 / room;
    *gradient = {total[0], total[1], total[2], total[3], 0.5 * tails - c * shares / room - seen_ * slope};
  }
  const double constant = log_gamma(c) - log_gamma(0.5 * g.nu) - 0.5 * std::log(std::numbers::pi * room);
  return {.value = 0.5 * log_variances + c * tails - seen_ * constant, .next = h};
}

Garch bounded(const Free& p, bool tilted) {
  const double persistence = kPersistence * sigmoid(p[1]), shocks = persistence * sigmoid(p[2]);
  const double tilt = tilted ? sigmoid(p[3]) : 0.5;
  return {.omega = std::exp(p[0]),
          .gain = 2 * shocks * (1 - tilt),
          .loss = 2 * shocks * tilt,
          .beta = persistence - shocks,
          .nu = kLightest + kSpan * sigmoid(p[4])};
}

double objective(const Free& p, const Window& window, bool tilted, Free* gradient) {
  if (std::ranges::any_of(p, [](double v) { return std::abs(v) > 30; })) return std::numeric_limits<double>::infinity();
  const Garch g = bounded(p, tilted);
  if (gradient == nullptr) return window.read(g).value;
  Gradient d{};
  const double value = window.read(g, &d).value;
  const double a = sigmoid(p[1]), b = sigmoid(p[2]), tilt = tilted ? sigmoid(p[3]) : 0.5, tail = sigmoid(p[4]);
  const double persistence = kPersistence * a, shocks = persistence * b;
  const double along = 2 * (1 - tilt) * d[1] + 2 * tilt * d[2];
  *gradient = {d[0] * g.omega, persistence * (1 - a) * (along * b + d[3] * (1 - b)), shocks * (1 - b) * (along - d[3]),
               tilted ? 2 * shocks * tilt * (1 - tilt) * (d[2] - d[1]) : 0.0, d[4] * kSpan * tail * (1 - tail)};
  return value;
}

namespace {

struct Point {
  Free p;
  double value;
  int evaluations;
};

double dot(const Free& a, const Free& b) {
  double s = 0;
  for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}

double largest(const Free& a) {
  double most = 0;
  for (double v : a) most = std::max(most, std::abs(v));
  return most;
}

// Broyden, Fletcher, Goldfarb and Shanno, with a step that shrinks until the value goes down enough.
Point descend(Free x, const Window& window, bool tilted) {
  constexpr std::size_t n = std::tuple_size_v<Free>;
  Free g{};
  double f = objective(x, window, tilted, &g);
  int evaluations = 1, small = 0;
  std::array<Free, n> inverse{};
  const auto reset = [&inverse] {
    for (std::size_t i = 0; i < n; ++i) {
      inverse[i].fill(0.0);
      inverse[i][i] = 0.02;
    }
  };
  reset();
  for (int iteration = 0; iteration < 300 && small < 3 && largest(g) >= 1e-5; ++iteration) {
    Free step{};
    for (std::size_t i = 0; i < n; ++i) step[i] = -dot(inverse[i], g);
    double slope = dot(step, g);
    if (slope >= 0) {
      reset();
      for (std::size_t i = 0; i < n; ++i) step[i] = -0.02 * g[i];
      slope = dot(step, g);
    }
    const double reach = largest(step);
    double scale = reach > 2 ? 2 / reach : 1.0, next_f = 0;
    Free next{}, next_g{};
    bool accepted = false;
    for (int k = 0; k < 30 && !accepted; ++k, scale *= 0.35) {
      for (std::size_t i = 0; i < n; ++i) next[i] = x[i] + scale * step[i];
      next_f = objective(next, window, tilted, &next_g);
      ++evaluations;
      accepted = next_f <= f + 1e-4 * scale * slope;
    }
    if (!accepted) break;
    Free s{}, z{};
    for (std::size_t i = 0; i < n; ++i) {
      s[i] = next[i] - x[i];
      z[i] = next_g[i] - g[i];
    }
    const double curvature = dot(s, z);
    if (curvature > 1e-12) {
      Free hz{};
      for (std::size_t i = 0; i < n; ++i) hz[i] = dot(inverse[i], z);
      const double k = (curvature + dot(z, hz)) / (curvature * curvature);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j)
          inverse[i][j] += k * s[i] * s[j] - (hz[i] * s[j] + s[i] * hz[j]) / curvature;
      }
    }
    small = f - next_f < 1e-8 * (std::abs(f) + 1) ? small + 1 : 0;
    x = next;
    f = next_f;
    g = next_g;
  }
  return {x, f, evaluations};
}

}  // namespace

double evaluate(const Garch& garch, std::span<const double> returns) {
  const Window window(returns);
  Garch divided = garch;
  divided.omega /= window.scale() * window.scale();
  return window.read(divided).value + window.lost();
}

std::optional<Fit> fit(std::span<const double> returns, bool tilted, int starts) {
  const Window window(returns);
  if (window.still()) return std::nullopt;
  std::vector<std::pair<double, Free>> grid;
  for (double persistence : {0.3, 0.8, 0.95, 0.99}) {
    for (double share : {0.03, 0.1, 0.3}) {
      for (double nu : {4.0, 8.0}) {
        for (double tilt : {0.5, 0.9}) {
          if (tilt != 0.5 && !tilted) continue;
          const Free p{std::log(1 - persistence), logit(persistence), logit(share), logit(tilt),
                       logit((nu - kLightest) / kSpan)};
          grid.emplace_back(objective(p, window, tilted), p);
        }
      }
    }
  }
  std::ranges::sort(grid, {}, [](const auto& e) { return e.first; });
  Point best{grid.front().second, std::numeric_limits<double>::infinity(), 0};
  int evaluations = static_cast<int>(grid.size()), used = 0;
  std::vector<double> tried;  // the best points of the grid, one for each level of persistence
  for (const auto& [value, p] : grid) {
    if (used == starts) break;
    if (std::ranges::find(tried, p[1]) != tried.end()) continue;
    tried.push_back(p[1]);
    ++used;
    const Point found = descend(p, window, tilted);
    evaluations += found.evaluations;
    if (found.value < best.value) best = found;
  }
  Garch garch = bounded(best.p, tilted);
  Reading reading = window.read(garch);
  const double unit = window.scale() * window.scale();
  garch.omega *= unit;
  reading.next *= unit;
  reading.value += window.lost();
  return Fit{.garch = garch, .reading = reading, .evaluations = evaluations};
}

}  // namespace quantlab
