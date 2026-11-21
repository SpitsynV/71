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
        // Тест 1: кубический многочлен (u^(5) = 0)
        return 6.0 * (alpha - 1.0) + x * x + (alpha - 1.0) * x * x * x;
    } else if (func_id == 1) {
        return 1.0;
    } else if (func_id == 2) {
        return std::exp(x);
    } else if (func_id == 3) {
        return std::sin(M_PI * x);
    } else if (func_id == 4) {
        // Тест 2: 5-я степень (u^(5) != 0, сходимость O(h^2))
        return (59.0 + alpha) * x * x + std::pow(x, 5);
    }
    return 0.0;
}

double get_u_exact(double x, double alpha, int func_id) {
    if (func_id == 0) {
        return x * x + (alpha - 1.0) * x * x * x;
    } else if (func_id == 4) {
        return std::pow(x, 5) + (alpha - 1.0) * x * x;
    }
    return -1.0; 
}

GridResult solve_problem12(int N, double alpha, int func_id, bool verbose) {
    if (N < 4) {
        throw std::invalid_argument("Число узлов N должно быть >= 4 для 5-точечной схемы!");
    }

    double h = 1.0 / (N + 1);

    std::vector<std::vector<double>> A(N, std::vector<double>(N, 0.0));
    std::vector<double> F(N, 0.0);

    // 1. Узел x_1 (i = 0)
    double x1 = 1.0 * h;
    A[0][0] = 2.0 * h * h * h - 1.0;
    A[0][1] = -2.0;
    A[0][2] = 1.0;
    F[0] = 2.0 * h * h * h * get_f(x1, alpha, func_id);

    // 2. Узел x_2 (i = 1)
    if (N > 1) {
        double x2 = 2.0 * h;
        A[1][0] = 2.0;
        A[1][1] = 2.0 * h * h * h;
        A[1][2] = -2.0;
        if (N > 2) A[1][3] = 1.0;
        F[1] = 2.0 * h * h * h * get_f(x2, alpha, func_id);
    }

    // 3. Внутренние узлы (i = 2 ... N-3)
    for (int i = 2; i <= N - 3; ++i) {
        double xi = (i + 1) * h;
        A[i][i - 2] = -1.0;
        A[i][i - 1] = 2.0;
        A[i][i]     = 2.0 * h * h * h;
        A[i][i + 1] = -2.0;
        A[i][i + 2] = 1.0;
        F[i] = 2.0 * h * h * h * get_f(xi, alpha, func_id);
    }

    // 4. Предкрайний узел x_{N-1} (i = N-2)
    if (N >= 3) {
        int i = N - 2;
        double xi = (i + 1) * h;
        if (i - 2 >= 0) A[i][i - 2] = -1.0;
        A[i][i - 1] = 2.0;
        A[i][i]     = 2.0 * h * h * h;
        A[i][i + 1] = -2.0;
        F[i] = 2.0 * h * h * h * get_f(xi, alpha, func_id) - alpha;
    }

    // 5. Крайний узел x_N (i = N-1)
    if (N >= 4) {
        int i = N - 1;
        double xi = (i + 1) * h;
        A[i][i - 3] = 1.0;
        A[i][i - 2] = -6.0;
        A[i][i - 1] = 12.0;
        A[i][i]     = 2.0 * h * h * h - 10.0;
        F[i] = 2.0 * h * h * h * get_f(xi, alpha, func_id) - 3.0 * alpha;
    }

    // --- Замер времени решения СЛАУ ---
    auto t_start = std::chrono::high_resolution_clock::now();
    
    std::vector<double> u_inner = solve_band_system(A, F, 3, 2);
    
    auto t_end = std::chrono::high_resolution_clock::now();
    double solve_time_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    // --- Расчет вектора невязки R = A * u_inner - F ---
    std::vector<double> R(N, 0.0);
    double max_residual = 0.0;
    for (int i = 0; i < N; ++i) {
        double Ax_i = 0.0;
        for (int j = 0; j < N; ++j) {
            Ax_i += A[i][j] * u_inner[j];
        }
        R[i] = Ax_i - F[i];
        if (std::abs(R[i]) > max_residual) {
            max_residual = std::abs(R[i]);
        }
    }

    // --- Печать подробной информации при N <= 5 или флаге verbose ---
    if (N <= 5 || verbose) {
        std::cout << "\n======================================================\n";
        std::cout << " [DEBUG] ПОЛНЫЙ ВЫВОД ДЛЯ СЛАУ N = " << N << "\n";
        std::cout << "======================================================\n";
        
        std::cout << "\n1. Матрица A (" << N << "x" << N << "):\n";
        for (int i = 0; i < N; ++i) {
            std::cout << "  [строка " << i << "]: ";
            for (int j = 0; j < N; ++j) {
                std::cout << std::setw(10) << std::fixed << std::setprecision(4) << A[i][j] << " ";
            }
            std::cout << "\n";
        }

        std::cout << "\n2. Вектор правой части F:\n";
        for (int i = 0; i < N; ++i) {
            std::cout << "  F[" << i << "] = " << std::scientific << std::setprecision(6) << F[i] << "\n";
        }

        std::cout << "\n3. Вектор решения u_inner:\n";
        for (int i = 0; i < N; ++i) {
            std::cout << "  u[" << i << "] = " << std::scientific << std::setprecision(6) << u_inner[i] << "\n";
        }

        std::cout << "\n4. Вектор невязки R = A*u - F:\n";
        for (int i = 0; i < N; ++i) {
            std::cout << "  R[" << i << "] = " << std::scientific << std::setprecision(6) << R[i] << "\n";
        }
        std::cout << "======================================================\n\n";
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
        throw std::runtime_error("Не удалось открыть файл для записи: " + filename);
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