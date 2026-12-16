#include "grid.hpp"
#include "solver.hpp"
#include <fstream>
#include <iostream>
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include <chrono>

double get_f(double x, double alpha, int func_id) {
    if (func_id == 0) {
        return 6.0 * (alpha - 1.0) + x * x + (alpha - 1.0) * x * x * x;
    } else if (func_id == 1) {
        return 1.0;
    } else if (func_id == 2) {
        return std::exp(x);
    } else if (func_id == 3) {
        return std::sin(M_PI * x);
    } else if (func_id == 4) {
        return (59.0 + alpha) * x * x + std::pow(x, 5);
    } else if (func_id == 5) {
        return std::sin(5.0 * M_PI * x);
    } else if (func_id == 6) {
        return std::exp(x)*std::sin(5.0 * M_PI * x);
    } else if (func_id == 7) {
        return std::exp(-x);
    }
    return 0.0;
}

double get_u_exact(double x, double alpha, int func_id) {
    if (func_id == 0) {
        return x * x + (alpha - 1.0) * x * x * x;
    } else if (func_id == 4) {
        return std::pow(x, 5) + (alpha - 1.0) * x * x;
    } else if (func_id == 3 || func_id == 5) { // Поддерживаем sin(pi*x) и sin(5*pi*x)
        double w = (func_id == 3) ? M_PI : 5.0 * M_PI;
        double w3 = w * w * w;
        double w6 = w3 * w3;
        
        double A = 1.0 / (1.0 + w6);
        double B = w3 / (1.0 + w6);
        
        // Коэффициенты матрицы 3x3 из теории получили...
        double s3 = std::sqrt(3.0) / 2.0;
        double e_half = std::exp(0.5);
        double e_minus1 = std::exp(-1.0);
        
        double m20 = -1.0, m21 = 0.5, m22 = s3;
        double m30 = e_minus1, m31 = e_half * std::cos(s3), m32 = e_half * std::sin(s3);
        
        // Правая часть системы для C1, C2, C3
        double r1 = -B;
        double r2 = -A * w;
        double r3 = alpha - A * std::sin(w) - B * std::cos(w);
        
        // Решение системы 3x3 методом Крамера
        double detM = 1.0 * (m21 * m32 - m22 * m31) - 1.0 * (m20 * m32 - m22 * m30);
        
        double detC1 = r1 * (m21 * m32 - m22 * m31) - 1.0 * (r2 * m32 - m22 * r3);
        double detC2 = 1.0 * (r2 * m32 - m22 * r3) - r1 * (m20 * m32 - m22 * m30);
        double detC3 = 1.0 * (m21 * r3 - r2 * m31) - 1.0 * (m20 * r3 - r2 * m30) + r1 * (m20 * m31 - m21 * m30);
        
        double C1 = detC1 / detM;
        double C2 = detC2 / detM;
        double C3 = detC3 / detM;
        
        // Итоговое точное решение
        double v = C1 * std::exp(-x) + std::exp(0.5 * x) * (C2 * std::cos(s3 * x) + C3 * std::sin(s3 * x));
        double up = A * std::sin(w * x) + B * std::cos(w * x);
        
        return v + up;
    }
    return -1.0; 
}

GridResult solve_problem12(int N, double alpha, int func_id, bool verbose) {
    if (N < 4) {
        throw std::invalid_argument("Число узлов N должно быть >= 4!");
    }

    double h = 1.0 / (N + 1);

    std::vector<std::vector<double>> A(N, std::vector<double>(6, 0.0));
    std::vector<double> F(N, 0.0);

    // 1. Узел x_1
    double x1 = 1.0 * h;
    A[0][3] = 2.0 * h * h * h - 1.0;
    A[0][4] = -2.0;
    A[0][5] = 1.0;
    F[0] = 2.0 * h * h * h * get_f(x1, alpha, func_id);

    // 2. Узел x_2
    if (N > 1) {
        double x2 = 2.0 * h;
        A[1][2] = 2.0;
        A[1][3] = 2.0 * h * h * h;
        A[1][4] = -2.0;
        if (N > 2) A[1][5] = 1.0;
        F[1] = 2.0 * h * h * h * get_f(x2, alpha, func_id);
    }

    // 3. Внутренние узлы (i = 2 ... N-3)
    for (int i = 2; i <= N - 3; ++i) {
        double xi = (i + 1) * h;
        A[i][1] = -1.0;
        A[i][2] = 2.0;
        A[i][3] = 2.0 * h * h * h;
        A[i][4] = -2.0;
        A[i][5] = 1.0;
        F[i] = 2.0 * h * h * h * get_f(xi, alpha, func_id);
    }

    // 4. Предпосл узел x_{N-1} 
    if (N >= 3) {
        int i = N - 2;
        double xi = (i + 1) * h;
        if (i - 2 >= 0) A[i][1] = -1.0;
        A[i][2] = 2.0;
        A[i][3] = 2.0 * h * h * h;
        A[i][4] = -2.0;
        F[i] = 2.0 * h * h * h * get_f(xi, alpha, func_id) - alpha;
    }

    // 5. Посл узел x_N 
    if (N >= 4) {
        int i = N - 1;
        double xi = (i + 1) * h;
        A[i][0] = 1.0;
        A[i][1] = -6.0;
        A[i][2] = 12.0;
        A[i][3] = 2.0 * h * h * h - 10.0;
        F[i] = 2.0 * h * h * h * get_f(xi, alpha, func_id) - 3.0 * alpha;
    }

    std::vector<std::vector<double>> A_orig = A;
    std::vector<double> F_orig = F;

    // Замер времени решения
    auto t_start = std::chrono::high_resolution_clock::now();
    std::vector<double> u_inner = solve_band_system(A, F, 3, 2);
    auto t_end = std::chrono::high_resolution_clock::now();
    double solve_time_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    // Расчет невязки
    double max_residual = 0.0;
    for (int i = 0; i < N; ++i) {
        double Ax_i = 0.0;
        int j_start = std::max(0, i - 3);
        int j_end   = std::min(N - 1, i + 2);
        for (int j = j_start; j <= j_end; ++j) {
            Ax_i += A_orig[i][j - i + 3] * u_inner[j];
        }
        double R_i = Ax_i - F_orig[i];
        if (std::abs(R_i) > max_residual) {
            max_residual = std::abs(R_i);
        }
    }
    /// Проверка на мал матр
    if (N <= 5 || verbose) {
        std::cout << "\n--- DEBUG: МАТРИЦА A (" << N << "x6) ---\n";
        for (int i = 0; i < N; ++i) {
            std::cout << "  Row " << i << ": ";
            for (int k = 0; k < 6; ++k) {
                std::cout << std::setw(10) << std::fixed << std::setprecision(4) << A_orig[i][k] << " ";
            }
            std::cout << "\n";
        }
    }

    GridResult res;
    res.N = N;
    res.h = h;
    res.alpha = alpha;
    res.func_id = func_id;
    res.residual_norm = max_residual;
    res.solve_time_ms = solve_time_ms;

    res.x.resize(N + 2);
    res.u_num.resize(N + 2);
    res.u_exact.resize(N + 2);
    res.error.resize(N + 2);

    res.x[0] = 0.0;
    res.u_num[0] = 0.0;
    res.u_exact[0] = get_u_exact(0.0, alpha, func_id);
    res.error[0] = (res.u_exact[0] != -1.0) ? std::abs(res.u_num[0] - res.u_exact[0]) : 0.0;

    double max_err = res.error[0];

    for (int i = 0; i < N; ++i) {
        res.x[i + 1] = (i + 1) * h;
        res.u_num[i + 1] = u_inner[i];
        res.u_exact[i + 1] = get_u_exact(res.x[i + 1], alpha, func_id);

        if (res.u_exact[i + 1] != -1.0) {
            res.error[i + 1] = std::abs(res.u_num[i + 1] - res.u_exact[i + 1]);
            if (res.error[i + 1] > max_err) {
                max_err = res.error[i + 1];
            }
        } else {
            res.error[i + 1] = 0.0;
        }
    }

    res.x[N + 1] = 1.0;
    res.u_num[N + 1] = alpha;
    res.u_exact[N + 1] = get_u_exact(1.0, alpha, func_id);
    res.error[N + 1] = (res.u_exact[N + 1] != -1.0) ? std::abs(res.u_num[N + 1] - res.u_exact[N + 1]) : 0.0;

    res.max_error = max_err;

    return res;
}

void save_to_csv(const GridResult& res, const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Не удалось открыть файл: " + filename);
    }

    file << std::scientific << std::setprecision(8);
    file << "x,u_num,u_exact,error\n";

    for (size_t i = 0; i < res.x.size(); ++i) {
        file << res.x[i] << ","
             << res.u_num[i] << ","
             << res.u_exact[i] << ","
             << res.error[i] << "\n";
    }

    file.close();
}