#include "grid.hpp"
#include <iostream>
#include <string>
#include <cstdlib>

void print_help() {
    std::cout << "Использование: ./solver [опции]\n"
              << "Опции:\n"
              << "  --N <int>        Число внутренних узлов (N >= 4, по умолчанию: 100)\n"
              << "  --alpha <double> Параметр краевого условия u(1)=alpha (по умолчанию: 1.0)\n"
              << "  --func <int>     ID правой части f(x):\n"
              << "                     0: тест 3-й степени (u_exact = x^2 + (alpha-1)x^3)\n"
              << "                     1: const = 1\n"
              << "                     2: exp(x)\n"
              << "                     3: sin(pi*x)\n"
              << "                     4: тест 5-й степени (u_exact = x^5 + (alpha-1)x^2)\n"
              << "  --out <string>   Путь к выходному CSV-файлу (по умолчанию: output.csv)\n"
              << "  --verbose        Принудительный полный вывод матрицы A и невязки R\n"
              << "  --help           Показать эту справку\n";
}

int main(int argc, char* argv[]) {
    int N = 100;
    double alpha = 1.0;
    int func_id = 0;
    bool verbose = false;
    std::string out_filename = "output.csv";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--N" && i + 1 < argc) {
            N = std::atoi(argv[++i]);
        } else if (arg == "--alpha" && i + 1 < argc) {
            alpha = std::atof(argv[++i]);
        } else if (arg == "--func" && i + 1 < argc) {
            func_id = std::atoi(argv[++i]);
        } else if (arg == "--out" && i + 1 < argc) {
            out_filename = argv[++i];
        } else if (arg == "--verbose") {
            verbose = true;
        } else if (arg == "--help") {
            print_help();
            return 0;
        }
    }

    try {
        GridResult res = solve_problem12(N, alpha, func_id, verbose);
        save_to_csv(res, out_filename);

        std::cout << "------------------------------------------------------\n"
                  << "Расчет успешно завершен!\n"
                  << "  Узлов (N)        = " << res.N << "\n"
                  << "  Шаг (h)          = " << res.h << "\n"
                  << "  Alpha            = " << res.alpha << "\n"
                  << "  Func ID          = " << res.func_id << "\n"
                  << "  Время счета СЛАУ = " << res.solve_time_ms << " ms\n"
                  << "  Невязка ||Ax-F|| = " << std::scientific << res.residual_norm << "\n";
        
        if (res.u_exact[0] != -1.0) {
            std::cout << "  Max Ошибка |u-u*| = " << std::scientific << res.max_error << "\n";
        }
        std::cout << "------------------------------------------------------\n"
                  << "Результаты сохранены в: " << out_filename << "\n";

    } catch (const std::exception& e) {
        std::cerr << "ОШИБКА: " << e.what() << "\n";
        return 1;
    }

    return 0;
}