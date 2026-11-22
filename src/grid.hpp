#ifndef GRID_HPP
#define GRID_HPP

#include <vector>
#include <string>

struct GridResult {
    int N;
    double h;
    double alpha;
    int func_id;
    std::vector<double> x;        // Координаты узлов (0..N+1)
    std::vector<double> u_num;
    std::vector<double> u_exact;  // Точное решение (если есть)
    std::vector<double> error;    // Погрешность |u_num - u_exact|
    double max_error;             // Норма погрешности max|u_num - u_exact|
    double residual_norm;         // Норма невязки ||A*u - F||_inf
    double solve_time_ms;        
};

double get_f(double x, double alpha, int func_id);
double get_u_exact(double x, double alpha, int func_id);

GridResult solve_problem12(int N, double alpha, int func_id, bool verbose = false);

void save_to_csv(const GridResult& res, const std::string& filename);

#endif // GRID_HPP