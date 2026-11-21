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

    // Прямой ход исключения Гаусса для ленточной матрицы
    for (int k = 0; k < n; ++k) {
        if (std::abs(A[k][k]) < 1e-15) {
            throw std::runtime_error("Нулевой или слишком маленький ведущий элемент в СЛАУ!");
        }

        int max_i = std::min(n - 1, k + lower_bandwidth);
        for (int i = k + 1; i <= max_i; ++i) {
            if (std::abs(A[i][k]) > 1e-15) {
                double factor = A[i][k] / A[k][k];
                int max_j = std::min(n - 1, k + lower_bandwidth + upper_bandwidth);
                for (int j = k; j <= max_j; ++j) {
                    A[i][j] -= factor * A[k][j];
                }
                F[i] -= factor * F[k];
            }
        }
    }

    // Обратный ход
    for (int i = n - 1; i >= 0; --i) {
        double sum = F[i];
        int max_j = std::min(n - 1, i + upper_bandwidth + lower_bandwidth);
        for (int j = i + 1; j <= max_j; ++j) {
            sum -= A[i][j] * u[j];
        }
        u[i] = sum / A[i][i];
    }

    return u;
}