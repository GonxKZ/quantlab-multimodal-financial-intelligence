// GARCH(1,1) and GJR(1,1) with Student-t errors, by maximum likelihood.
//
//   h[t+1] = omega + (gain or loss) * y[t]^2 + beta * h[t]
//
// `gain` follows a positive return and `loss` a negative one: in GARCH they are the same number. A return that is not
// finite is a session that nobody saw, so the variance moves as expected and the likelihood skips it. What came before
// the first return is guessed as `arch` does, and both libraries give the same likelihood.
#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace quantlab {

struct Garch {
  double omega, gain, loss, beta, nu;
};

using Gradient = std::array<double, 5>;  // with respect to the five numbers above, in that order

struct Reading {
  double value;  // negative log likelihood
  double next;   // variance of the session after the last one
};

// One series, ready to be read many times. It is divided by its own size, so a fit does not depend on the unit.
class Window {
 public:
  explicit Window(std::span<const double> returns);

  // Nobody saw it move, and then there is no variance to estimate.
  [[nodiscard]] bool still() const { return still_; }
  // The returns were divided by this number.
  [[nodiscard]] double scale() const { return scale_; }
  // What that division takes from the negative log likelihood.
  [[nodiscard]] double lost() const;

  // What the divided returns say about `garch`, with the slope of the likelihood when somebody asks for it.
  [[nodiscard]] Reading read(const Garch& garch, Gradient* gradient = nullptr) const;

 private:
  template <bool kWithGradient>
  Reading walk(const Garch& garch, Gradient* gradient) const;

  std::vector<double> gains_,
      losses_;  // squares, with a zero in the other one; NaN in both when nobody saw the session
  double seen_ = 0, scale_ = 1, before_ = 0;
  bool still_ = true;
};

struct Fit {
  Garch garch;
  Reading reading;
  int evaluations;  // of the likelihood
};

// What the search moves: omega, persistence, share of the shocks in it, tilt towards losses and nu, all without limits.
using Free = std::array<double, 5>;
Garch bounded(const Free& free, bool tilted);
double objective(const Free& free, const Window& window, bool tilted, Free* gradient = nullptr);

// Negative log likelihood of `returns`, in their own unit.
double evaluate(const Garch& garch, std::span<const double> returns);

// The best of `starts` searches, always from scratch. Nothing when the series never moves.
std::optional<Fit> fit(std::span<const double> returns, bool tilted, int starts);

}  // namespace quantlab
