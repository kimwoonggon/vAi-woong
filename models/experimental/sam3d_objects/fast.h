/*=============================================================================
  Written by   (contributor)
  Host side    Fast mode for the two flows (opt-in; the default path is not
               touched): some Euler steps reuse the network's output instead of
               running it. Re-implemented from the equations of Fast-SAM3D
               (Feng et al., arXiv 2602.05293, CC BY 4.0); no code taken.

                 Extrapolation (their Eq. 1-2): the output at a skipped time t
                 from the last two computed ones, first order in t:
                   v^(t) = v_a + (t - t_a) (v_a - v_b) / (t_a - t_b)
                 Layout tokens (Eq. 3-4): the line blended with the last
                 computed output, beta * line + (1 - beta) * v_a.
                 When to skip (Eq. 10-12, at the step level): the relative
                 change of the last two outputs per unit time, times the step,
                 is summed since the last computed step; a step runs the network
                 once that sum reaches the threshold (or after maxSkips in a row).

               Always computed: the first two steps (no slope yet), the last one,
               and the first step where CFG turns on or off (the guided output
               jumps there). Token carving (their Sec. 4.2 masks) is not here:
               zeroed tokens save no GPU time in a dense dispatch.
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3D_OBJECTS_FAST_H
#define EXPERIMENTAL_SAM3D_OBJECTS_FAST_H

#include <cmath>
#include <cstdint>
#include <vector>

namespace model::experimental::sam3d_objects {

struct FastConfig
{
    bool on = false;
    double threshold = 0.5;     // the summed relative change that forces a computed step
    uint32_t maxSkips = 1;      // skipped steps in a row at most
    double layoutBeta = 0.5;    // Eq. 4's beta for the pose tokens
};

// The last two computed outputs of one flow, flattened (the caller packs its tensors).
class StepCache
{
public:
    explicit StepCache(FastConfig c) : cfg_(c) {}

    // Whether step i (of n, at time t) may reuse; cfgNow: whether CFG is on at t.
    bool maySkip(uint32_t i, uint32_t n, double t, double dt, bool cfgNow)
    {
        if (!cfg_.on || have_ < 2 || i + 1 >= n || cfgNow != cfgAt_ || skipsInRow_ >= cfg_.maxSkips)
            return false;
        const double span = std::abs(ta_ - tb_);
        if (span <= 0)
            return false;
        // The relative change per unit time, over this step.
        const double eps = rel_ * std::abs(dt) / span;
        if (sum_ + eps >= cfg_.threshold)
            return false;
        sum_ += eps;
        ++skipsInRow_;
        ++skipped_;
        (void)t;
        return true;
    }

    // A computed output at time t (cfgNow: CFG on at t).
    void computed(double t, const std::vector<float>& v, bool cfgNow)
    {
        if (have_ >= 1)
        {
            vb_.swap(va_);
            tb_ = ta_;
        }
        va_ = v;
        ta_ = t;
        have_ = have_ < 2 ? have_ + 1 : 2;
        cfgAt_ = cfgNow;
        sum_ = 0;
        skipsInRow_ = 0;
        rel_ = 0;
        if (have_ == 2 && va_.size() == vb_.size())
        {
            double d2 = 0, b2 = 0;
            for (size_t k = 0; k < va_.size(); ++k)
            {
                const double d = double(va_[k]) - double(vb_[k]);
                d2 += d * d;
                b2 += double(vb_[k]) * double(vb_[k]);
            }
            rel_ = b2 > 0 ? std::sqrt(d2 / b2) : 0;
        }
    }

    // The output at t from the last two computed ones; [from, to) blended toward the last
    // computed output by layoutBeta (the layout tokens).
    std::vector<float> extrapolate(double t, size_t layoutFrom = 0, size_t layoutTo = 0) const
    {
        std::vector<float> v(va_.size());
        const double s = (t - ta_) / (ta_ - tb_);
        for (size_t k = 0; k < v.size(); ++k)
        {
            const double line = double(va_[k]) + s * (double(va_[k]) - double(vb_[k]));
            v[k] = float(k >= layoutFrom && k < layoutTo ? cfg_.layoutBeta * line + (1 - cfg_.layoutBeta) * va_[k] : line);
        }
        return v;
    }

    uint32_t skipped() const { return skipped_; }

private:
    FastConfig cfg_;
    std::vector<float> va_, vb_;
    double ta_ = 0, tb_ = 0, rel_ = 0, sum_ = 0;
    uint32_t have_ = 0, skipsInRow_ = 0, skipped_ = 0;
    bool cfgAt_ = false;
};

}   // namespace model::experimental::sam3d_objects

#endif   // EXPERIMENTAL_SAM3D_OBJECTS_FAST_H
