#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace skyjo_native {

class SmoothScoreSurface {
  public:
    explicit SmoothScoreSurface(std::array<double, 5> parameters) : beta(parameters) {
        for (int i = 0; i < 5; ++i) {
            if (!std::isfinite(beta[i]) || (i < 4 && beta[i] <= 0)) {
                throw std::invalid_argument("invalid smooth score coefficients");
            }
        }
        for (int i = low; i <= high; ++i) effects[i - low] = effect(i);
    }
    std::array<float, 2> operator()(int score0, int score1, int starter) const {
        if (starter != 0 && starter != 1) throw std::invalid_argument("invalid starter");
        double logit = at(score1) - at(score0) + (starter == 0 ? beta[4] : -beta[4]);
        double t = std::exp(-std::abs(logit)), small = t / (1 + t), large = 1 / (1 + t);
        return {float(logit >= 0 ? large : small), float(logit >= 0 ? small : large)};
    }
  private:
    static constexpr int low = -256, high = 99;
    std::array<double, 5> beta;
    std::array<double, high - low + 1> effects;
    double effect(int score) const {
        double value = score * beta[0] / 25.;
        for (int i = 1; i < 4; ++i) {
            double x = (double(score) - 25. * i) / 5.;
            double hinge = std::max(0., x) + std::log1p(std::exp(-std::abs(x)));
            value += (beta[i] - beta[i - 1]) * hinge / 5.;
        }
        return value;
    }
    double at(int score) const {
        return score >= low && score <= high ? effects[score - low] : effect(score);
    }
};
} // namespace skyjo_native
