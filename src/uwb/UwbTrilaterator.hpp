#pragma once

#include <cstddef>
#include "UwbTypes.hpp"

namespace uwb
{

struct UwbMeasurement
{
    double x_m = 0.0;
    double y_m = 0.0;
    double z_m = 0.0;
    double offset_m = 0.0;
    double raw_range_m = 0.0;
};

struct UwbSolveResult
{
    bool valid = false;
    double x_m = 0.0;
    double y_m = 0.0;
    double rmse_m = 0.0;
};

class UwbTrilaterator
{
public:
    static double horizontalRange(double rawRangeM, double offsetM, double dzM);

    static UwbSolveResult solve2D(const UwbMeasurement *meas,
                                  size_t count,
                                  double dzM,
                                  int twoAnchorSide,
                                  double maxRmseM);
};

} // namespace uwb
