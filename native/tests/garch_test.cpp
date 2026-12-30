// The kernel without Python: the likelihood against its definition, its gradient against differences, and the series
// that could break it. CTest runs this on a build with AddressSanitizer and UBSan.
#include "garch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <format>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <source_location>
#include <span>
#include <string_view>
#include <vector>

namespace {

using quantlab::Free;
using quantlab::Garch;
using quantlab::Window;

constexpr double kNothing = std::numeric_limits<double>::quiet_NaN();
constexpr Garch kTruth{.omega = 2e-6, .gain = 0.04, .loss = 0.12, .beta = 0.9, .nu = 6};

int& failures() {
  static int count = 0;
  return count;
}

void expect(bool holds, std::string_view what, std::source_location where = std::source_location::current()) {
  if (holds) return;
  ++failures();
  std::cerr << std::format("{}:{}: {}\n", where.function_name(), where.line(), what);
}

void close(double said, double wanted, double tolerance, std::source_location where = std::source_location::current()) {
  const bool near = std::abs(said - wanted) <= tolerance * std::max(1.0, std::abs(wanted));
  expect(near, std::format("{} is not {}", said, wanted), where);
}

// Returns of a GJR process with Student-t errors.
std::vector<double> simulated(std::size_t length, unsigned seed) {
  std::mt19937_64 random(seed);
  std::student_t_distribution<double> shock(kTruth.nu);
  double variance = 1e-4;
  std::vector<double> returns;
  for (std::size_t t = 0; t < length; ++t) {
    const double r = std::sqrt(variance * (kTruth.nu - 2) / kTruth.nu) * shock(random);
    returns.push_back(r);
    variance = kTruth.omega + (r < 0 ? kTruth.loss : kTruth.gain) * r * r + kTruth.beta * variance;
  }
  return returns;
}

std::vector<double> with_gaps(std::vector<double> returns) {
  for (std::size_t t = 0; t < returns.size(); t += 17) returns[t] = kNothing;
  return returns;
}

double log_gamma(double x) {
  int sign = 0;
  return lgamma_r(x, &sign);
}

// The same likelihood written as in a textbook, one density after another.
double definition(const Garch& g, std::span<const double> returns, double before) {
  const double half = 0.5 * (g.gain + g.loss) + g.beta;
  double h = g.omega + half * before, sum = 0;
  for (const double y : returns) {
    if (std::isnan(y)) {
      h = g.omega + half * h;
      continue;
    }
    sum -= log_gamma((g.nu + 1) / 2) - log_gamma(g.nu / 2) - 0.5 * std::log(std::numbers::pi * (g.nu - 2) * h) -
           (g.nu + 1) / 2 * std::log(1 + y * y / (h * (g.nu - 2)));
    h = g.omega + (y < 0 ? g.loss : g.gain) * y * y + g.beta * h;
  }
  return sum;
}

double backcast(std::span<const double> returns) {
  double sum = 0, weights = 0, weight = 1;
  int used = 0;
  for (const double y : returns) {
    if (std::isnan(y) || used == 75) continue;
    sum += weight * y * y;
    weights += weight;
    weight *= 0.94;
    ++used;
  }
  return sum / weights;
}

void the_likelihood_is_its_definition() {
  const auto whole = simulated(503, 1);  // not a multiple of the eight that go together
  for (const auto& returns : {whole, with_gaps(whole)}) {
    const auto first = std::ranges::find_if(returns, [](double y) { return !std::isnan(y); });
    close(quantlab::evaluate(kTruth, returns), definition(kTruth, {first, returns.end()}, backcast(returns)), 1e-10);
  }
}

void the_gradient_is_the_derivative() {
  const auto whole = simulated(300, 2);
  for (const auto& returns : {whole, with_gaps(whole)}) {
    const Window window(returns);
    const Garch g{.omega = 0.05, .gain = 0.03, .loss = 0.11, .beta = 0.88, .nu = 7};
    quantlab::Gradient exact{};
    const double value = window.read(g, &exact).value;
    close(value, window.read(g).value, 1e-12);
    constexpr std::array members{&Garch::omega, &Garch::gain, &Garch::loss, &Garch::beta, &Garch::nu};
    for (std::size_t i = 0; i < exact.size(); ++i) {
      Garch more = g, less = g;
      more.*members.at(i) += 1e-6;
      less.*members.at(i) -= 1e-6;
      close(exact.at(i), (window.read(more).value - window.read(less).value) / 2e-6, 1e-5);
    }
    for (const bool tilted : {false, true}) {
      const Free p{-3, 3, -2, 0.7, -4};
      Free slope{};
      close(quantlab::objective(p, window, tilted, &slope), quantlab::objective(p, window, tilted), 1e-12);
      for (std::size_t i = 0; i < p.size(); ++i) {
        Free more = p, less = p;
        more.at(i) += 1e-6;
        less.at(i) -= 1e-6;
        close(slope.at(i),
              (quantlab::objective(more, window, tilted) - quantlab::objective(less, window, tilted)) / 2e-6, 1e-5);
      }
    }
  }
}

void the_unit_of_the_returns_does_not_matter() {
  const auto returns = simulated(800, 3);
  std::vector<double> percent(returns.size());
  std::ranges::transform(returns, percent.begin(), [](double r) { return 100 * r; });
  const auto one = quantlab::fit(returns, true, 2), other = quantlab::fit(percent, true, 2);
  expect(one && other, "both have a fit");
  if (!one || !other) return;
  close(other->garch.omega / one->garch.omega, 1e4, 1e-6);
  close(other->reading.next / one->reading.next, 1e4, 1e-6);
  close(other->garch.beta, one->garch.beta, 1e-6);
  close(other->garch.nu, one->garch.nu, 1e-6);
  close(other->reading.value - one->reading.value, 800 * std::log(100.0), 1e-9);
}

void a_session_that_nobody_saw_moves_the_variance_as_expected() {
  auto returns = simulated(600, 4);
  const auto fitted = quantlab::fit(returns, true, 2);
  expect(fitted.has_value(), "there is a fit");
  if (!fitted) return;
  Garch g = fitted->garch;
  const Window seen(returns);
  returns.push_back(kNothing);
  g.omega /= seen.scale() * seen.scale();
  const auto before = seen.read(g), after = Window(returns).read(g);
  close(after.value, before.value, 1e-12);
  close(after.next, g.omega + (0.5 * (g.gain + g.loss) + g.beta) * before.next, 1e-12);
}

void what_comes_before_the_first_price_changes_nothing() {
  const auto returns = simulated(550, 5);
  std::vector<double> longer(450, kNothing);
  longer.insert(longer.end(), returns.begin(), returns.end());
  const auto one = quantlab::fit(returns, false, 2), other = quantlab::fit(longer, false, 2);
  expect(one && other, "both have a fit");
  if (one && other) close(other->reading.next, one->reading.next, 0);
}

void a_series_that_never_moves_has_no_fit() {
  expect(!quantlab::fit(std::vector<double>(500, 0.0), true, 2), "every return is zero");
  expect(!quantlab::fit(std::vector<double>(500, kNothing), true, 2), "nobody saw a price");
  expect(!quantlab::fit({}, true, 2), "there is nothing");
}

void the_strangest_series_give_numbers() {
  std::vector<double> alternate(499, 0.01), jump(500, 1e-9), quiet(1000, 0.0);
  for (std::size_t t = 1; t < alternate.size(); t += 2) alternate[t] = -0.01;
  jump.back() = 0.9;
  quiet[500] = 0.01;
  const std::vector<double> infinite{0.01, std::numeric_limits<double>::infinity(), -0.02, 0.01};
  for (const auto& returns : {alternate, jump, quiet, infinite, std::vector{0.01}, std::vector{-1e-160, 1e-160},
                              std::vector{1e150, -1e150}}) {
    for (const bool tilted : {false, true}) {
      const auto found = quantlab::fit(returns, tilted, 3);
      expect(found.has_value(), "there is a fit");
      if (!found) continue;
      const auto& [g, reading, evaluations] = *found;
      expect(std::isfinite(reading.value) && reading.next > 0 && std::isfinite(reading.next), "the answer is a number");
      expect(g.omega > 0 && g.gain >= 0 && g.loss >= 0 && g.beta >= 0, "no coefficient is negative");
      expect(0.5 * (g.gain + g.loss) + g.beta < 1 && g.nu > 2 && g.nu <= 500, "the variance is finite");
      expect(evaluations > 0, "somebody counted");
    }
  }
}

}  // namespace

int main() {
  try {
    the_likelihood_is_its_definition();
    the_gradient_is_the_derivative();
    the_unit_of_the_returns_does_not_matter();
    a_session_that_nobody_saw_moves_the_variance_as_expected();
    what_comes_before_the_first_price_changes_nothing();
    a_series_that_never_moves_has_no_fit();
    the_strangest_series_give_numbers();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return failures() == 0 ? 0 : 1;
}
