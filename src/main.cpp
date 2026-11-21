#include "grid.hpp"
#include <iostream>
#include <string>
#include <cstdlib>

void print_help() {
    std::cout << "Использование: ./solver [опции]\n"
              << "Опции:\n"
              << "  --N <int>        Число внутренних узлов (N >= 4, по умолчанию: 100)\n"
              << "  --alpha <double> Параметр краевого условия u(1)=alpha (по умолчанию: 1.0)\n"
              << "  --func <int>     ID правой части f(x) (0..4, по умолчанию: 0)\n"
              << "  --out <string>   Путь к выходному CSV-файлу (по умолчанию: output.csv)\n"
              << "  --verbose        Принудительный вывод компактной матрицы A\n"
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
        if (arg == "--N") {
            if (i + 1 >= argc) {
                std::cerr << "ОШИБКА: Флаг --N требует указания числа узлов!\n";
                return 1;
            }
            N = std::atoi(argv[++i]);
        } else if (arg == "--alpha") {
            if (i + 1 >= argc) {
                std::cerr << "ОШИБКА: Флаг --alpha требует числового значения!\n";
                return 1;
            }
            alpha = std::atof(argv[++i]);
        } else if (arg == "--func") {
            if (i + 1 >= argc) {
                std::cerr << "ОШИБКА: Флаг --func требует целочисленного значения!\n";
                return 1;
            }
            func_id = std::atoi(argv[++i]);
        } else if (arg == "--out") {
            if (i + 1 >= argc) {
                std::cerr << "ОШИБКА: Флаг --out требует указания пути к файлу!\n";
                return 1;
            }
            out_filename = argv[++i];
        } else if (arg == "--verbose") {
            verbose = true;
        } else if (arg == "--help") {
            print_help();
            return 0;
        } else {
            std::cerr << "ОШИБКА: Неизвестный параметр '" << arg << "'!\n";
            print_help();
            return 1;
        }
    }

    // --- Валидация параметров ---
    if (N < 4) {
        std::cerr << "ОШИБКА: Число узлов N должно быть >= 4 (передано N = " << N << ")!\n";
        return 1;
    }
    if (func_id < 0 || func_id > 4) {
        std::cerr << "ОШИБКА: Некорректный func_id = " << func_id << ". Допустимы только значения 0, 1, 2, 3, 4!\n";
        return 1;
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
        
        // Исправленная проверка первого элемента вектора u_exact
        if (!res.u_exact.empty() && res.u_exact[0] != -1.0) {
            std::cout << "  Max Ошибка |u-u*| = " << std::scientific << res.max_error << "\n";
        }
        std::cout << "------------------------------------------------------\n"
                  << "Результаты сохранены в: " << out_filename << "\n";

    } catch (const std::exception& e) {
        std::cerr << "ОШИБКА ВЫПОЛНЕНИЯ: " << e.what() << "\n";
        return 1;
    }

    return 0;
}