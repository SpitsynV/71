#ifndef SOLVER_HPP
#define SOLVER_HPP

#include <vector>

std::vector<double> solve_band_system(
    std::vector<std::vector<double>>& A,
    std::vector<double>& F,
    int lower_bandwidth = 3,
    int upper_bandwidth = 2
);

#endif // SOLVER_HPP