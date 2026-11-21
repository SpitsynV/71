#include "solver.hpp"
#include <stdexcept>
#include <cmath>
#include <algorithm>

std::vector<double> solve_band_system(
    std::vector<std::vector<double>>& A,
    std::vector<double>& F,
    int lower_bandwidth,
    int upper_bandwidth
) {
    int n = A.size();
    std::vector<double> u(n, 0.0);

    for (int k = 0; k < n; ++k) {
        if (std::abs(A[k][3]) < 1e-15) {
            throw std::runtime_error("Нулевой или слишком маленький ведущий элемент в СЛАУ!");
        }

        int max_i = std::min(n - 1, k + lower_bandwidth);
        for (int i = k + 1; i <= max_i; ++i) {
            int col_ik = k - i + 3;
            if (col_ik >= 0 && col_ik < 6 && std::abs(A[i][col_ik]) > 1e-15) {
                double factor = A[i][col_ik] / A[k][3];
                int max_j = std::min(n - 1, k + upper_bandwidth);
                for (int j = k; j <= max_j; ++j) {
                    int col_ij = j - i + 3;
                    int col_kj = j - k + 3;
                    if (col_ij >= 0 && col_ij < 6 && col_kj >= 0 && col_kj < 6) {
                        A[i][col_ij] -= factor * A[k][col_kj];
                    }
                }
                F[i] -= factor * F[k];
            }
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        double sum = F[i];
        int max_j = std::min(n - 1, i + upper_bandwidth);
        for (int j = i + 1; j <= max_j; ++j) {
            int col_ij = j - i + 3;
            if (col_ij >= 0 && col_ij < 6) {
                sum -= A[i][col_ij] * u[j];
            }
        }
        u[i] = sum / A[i][3];
    }

    return u;
}