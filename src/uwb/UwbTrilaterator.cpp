#include "UwbTrilaterator.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace uwb
{

double UwbTrilaterator::horizontalRange(double rawRangeM, double offsetM, double dzM)
{
    const double rCorr = std::max(0.0, rawRangeM + offsetM);
    const double horizSq = rCorr * rCorr - dzM * dzM;
    return (horizSq > 0.0) ? std::sqrt(horizSq) : 0.0;
}

UwbSolveResult UwbTrilaterator::solve2D(const UwbMeasurement *meas,
                                        size_t count,
                                        double dzM,
                                        int twoAnchorSide,
                                        double maxRmseM)
{
    UwbSolveResult res{};
    if (!meas || count < 2 || count > kMaxUwbAnchors)
    {
        return res;
    }

    std::array<double, kMaxUwbAnchors> rh{};
    for (size_t i = 0; i < count; ++i)
    {
        rh[i] = horizontalRange(meas[i].raw_range_m, meas[i].offset_m, dzM);
    }

    auto computeRmse = [&](double x, double y) -> double {
        double sumSq = 0.0;
        for (size_t i = 0; i < count; ++i)
        {
            const double d = std::hypot(x - meas[i].x_m, y - meas[i].y_m);
            const double err = d - rh[i];
            sumSq += err * err;
        }
        return std::sqrt(sumSq / static_cast<double>(count));
    };

    // Exact 2-anchor circle-circle intersection
    if (count == 2)
    {
        const double dx = meas[1].x_m - meas[0].x_m;
        const double dy = meas[1].y_m - meas[0].y_m;
        const double D = std::hypot(dx, dy);
        if (D < 1e-6)
        {
            return res;
        }
        const double ux = dx / D;
        const double uy = dy / D;
        const double nx = -uy;
        const double ny = ux;
        const double a = (rh[0] * rh[0] - rh[1] * rh[1] + D * D) / (2.0 * D);
        const double hSq = rh[0] * rh[0] - a * a;
        const double h = (hSq > 0.0) ? std::sqrt(hSq) : 0.0;
        const double side = (twoAnchorSide >= 0) ? 1.0 : -1.0;

        res.x_m = meas[0].x_m + a * ux + side * h * nx;
        res.y_m = meas[0].y_m + a * uy + side * h * ny;
        res.rmse_m = computeRmse(res.x_m, res.y_m);
        res.valid = std::isfinite(res.x_m) && std::isfinite(res.y_m) && (res.rmse_m <= maxRmseM);
        return res;
    }

    // 3+ anchors: linearized least squares initial guess (anchor 0 as reference)
    double ata00 = 0.0, ata01 = 0.0, ata11 = 0.0;
    double atb0 = 0.0, atb1 = 0.0;
    const double x0 = meas[0].x_m;
    const double y0 = meas[0].y_m;
    const double r0Sq = rh[0] * rh[0];
    const double p0Sq = x0 * x0 + y0 * y0;

    for (size_t i = 1; i < count; ++i)
    {
        const double ai0 = 2.0 * (meas[i].x_m - x0);
        const double ai1 = 2.0 * (meas[i].y_m - y0);
        const double bi = (r0Sq - rh[i] * rh[i]) + (meas[i].x_m * meas[i].x_m + meas[i].y_m * meas[i].y_m - p0Sq);
        ata00 += ai0 * ai0;
        ata01 += ai0 * ai1;
        ata11 += ai1 * ai1;
        atb0 += ai0 * bi;
        atb1 += ai1 * bi;
    }

    double x = 0.0;
    double y = 0.0;
    const double det = ata00 * ata11 - ata01 * ata01;
    if (std::fabs(det) > 1e-9)
    {
        x = (ata11 * atb0 - ata01 * atb1) / det;
        y = (-ata01 * atb0 + ata00 * atb1) / det;
    }
    else
    {
        for (size_t i = 0; i < count; ++i)
        {
            x += meas[i].x_m;
            y += meas[i].y_m;
        }
        x /= static_cast<double>(count);
        y /= static_cast<double>(count);
    }

    // 2D Levenberg-Marquardt nonlinear refinement
    double lambda = 1e-3;
    double curCost = 0.0;
    for (size_t i = 0; i < count; ++i)
    {
        const double err = std::hypot(x - meas[i].x_m, y - meas[i].y_m) - rh[i];
        curCost += err * err;
    }

    for (int iter = 0; iter < 16; ++iter)
    {
        double jtj00 = 0.0, jtj01 = 0.0, jtj11 = 0.0;
        double jtr0 = 0.0, jtr1 = 0.0;
        for (size_t i = 0; i < count; ++i)
        {
            const double dx = x - meas[i].x_m;
            const double dy = y - meas[i].y_m;
            const double d = std::hypot(dx, dy);
            if (d < 1e-6)
            {
                continue;
            }
            const double jx = dx / d;
            const double jy = dy / d;
            const double r = d - rh[i];
            jtj00 += jx * jx;
            jtj01 += jx * jy;
            jtj11 += jy * jy;
            jtr0 += jx * r;
            jtr1 += jy * r;
        }

        const double h00 = jtj00 + lambda;
        const double h11 = jtj11 + lambda;
        const double hdet = h00 * h11 - jtj01 * jtj01;
        if (std::fabs(hdet) < 1e-12)
        {
            break;
        }

        const double stepX = -(h11 * jtr0 - jtj01 * jtr1) / hdet;
        const double stepY = -(-jtj01 * jtr0 + h00 * jtr1) / hdet;
        const double nx = x + stepX;
        const double ny = y + stepY;

        double newCost = 0.0;
        for (size_t i = 0; i < count; ++i)
        {
            const double err = std::hypot(nx - meas[i].x_m, ny - meas[i].y_m) - rh[i];
            newCost += err * err;
        }

        if (newCost < curCost)
        {
            x = nx;
            y = ny;
            curCost = newCost;
            lambda = std::max(1e-7, lambda * 0.3);
            if (std::hypot(stepX, stepY) < 1e-9)
            {
                break;
            }
        }
        else
        {
            lambda = std::min(1e4, lambda * 5.0);
        }
    }

    res.x_m = x;
    res.y_m = y;
    res.rmse_m = computeRmse(x, y);
    res.valid = std::isfinite(res.x_m) && std::isfinite(res.y_m) && (res.rmse_m <= maxRmseM);
    return res;
}

} // namespace uwb
