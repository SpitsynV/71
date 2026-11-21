#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import subprocess
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Настройка стилей для публикации/отчета ---
plt.rcParams['font.size'] = 11
plt.rcParams['lines.linewidth'] = 2.0
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['figure.autolayout'] = True

SOLVER_BIN = "./solver"
DATA_DIR = "data"
FIG_DIR = "figures"
TAB_DIR = "tables"

def ensure_dirs():
    """Создание необходимых директорий."""
    for d in [DATA_DIR, FIG_DIR, TAB_DIR]:
        os.makedirs(d, exist_ok=True)

def run_cpp_solver(N, alpha, func_id, out_filename):
    """Вызов C++ бинарника через командную строку."""
    cmd = [
        SOLVER_BIN,
        "--N", str(N),
        "--alpha", str(alpha),
        "--func", str(func_id),
        "--out", out_filename
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[ERROR] Ошибка выполнения C++ программы: {result.stderr}")
        return False
    return True

def experiment_convergence():
    """
    Эксперимент 1: Исследование порядка сходимости O(h^2) на тесте 5-й степени (func_id=4).
    """
    print("\n[--->] Запуск Эксперимента 1: Проверка порядка сходимости O(h^2)...")
    N_list = [10, 20, 40, 80, 160, 320]
    alpha = 1.0
    func_id = 4

    results = []
    prev_error = None

    for N in N_list:
        h = 1.0 / (N + 1)
        csv_file = os.path.join(DATA_DIR, f"conv_N{N}.csv")
        if run_cpp_solver(N, alpha, func_id, csv_file):
            df = pd.read_csv(csv_file)
            max_err = df['error'].max()
            
            ratio = (prev_error / max_err) if prev_error is not None else 1.0
            order = np.log2(ratio) if prev_error is not None else 0.0

            results.append({
                'N': N,
                'h': h,
                'max_error': max_err,
                'ratio': ratio,
                'order': order
            })
            prev_error = max_err

    df_res = pd.DataFrame(results)

    # 1. Печать таблицы в консоль
    print("\n--- Таблица сходимости (func_id = 4) ---")
    print(f"{'N':>6} | {'h':>12} | {'Max Error':>14} | {'Ratio':>8} | {'P (Порядок)':>10}")
    print("-" * 60)
    for _, row in df_res.iterrows():
        print(f"{int(row['N']):6d} | {row['h']:12.6e} | {row['max_error']:14.6e} | {row['ratio']:8.2f} | {row['order']:10.2f}")

    # 2. Сохранение таблицы в формате LaTeX
    tex_path = os.path.join(TAB_DIR, "convergence_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[h!]\n\\centering\n")
        f.write("\\caption{Исследование сходимости разностной схемы на тестовой задаче (func\\_id = 4)}\n")
        f.write("\\label{tab:convergence}\n")
        f.write("\\begin{tabular}{|c|c|c|c|c|}\n\\hline\n")
        f.write("$N$ & $h$ & Погрешность $\\|e\\|_C$ & Коэффициент $E(h)/E(h/2)$ & Порядок $P$ \\\\ \\hline\n")
        for idx, row in df_res.iterrows():
            ratio_str = f"{row['ratio']:.2f}" if idx > 0 else "-"
            order_str = f"{row['order']:.2f}" if idx > 0 else "-"
            f.write(f"{int(row['N'])} & {row['h']:.5e} & {row['max_error']:.5e} & {ratio_str} & {order_str} \\\\ \\hline\n")
        f.write("\\end{tabular}\n\\end{table}\n")
    print(f"[OK] LaTeX-таблица сохранена в: {tex_path}")

    # 3. График сходимости в двойном логарифмическом масштабе (Log-Log Plot)
    plt.figure(figsize=(7, 5))
    plt.loglog(df_res['h'], df_res['max_error'], 'o-', label='Численная погрешность $\|u - u_{h}\|_C$')
    
    # Эталонная прямая O(h^2)
    h_ref = df_res['h'].values
    err_ref = df_res['max_error'].iloc[0] * (h_ref / h_ref[0])**2
    plt.loglog(h_ref, err_ref, 'k--', label='Теоретический порядок $O(h^2)$')

    plt.xlabel("Шаг сетки $h$ (log scale)")
    plt.ylabel("Максимальная погрешность (log scale)")
    plt.title("Зависимость погрешности от шага сетки $h$")
    plt.legend()
    plt.grid(True, which="both", ls="--")
    
    fig_path = os.path.join(FIG_DIR, "convergence_plot.pdf")
    plt.savefig(fig_path)
    plt.savefig(os.path.join(FIG_DIR, "convergence_plot.png"))
    plt.close()
    print(f"[OK] График сходимости сохранен в: {fig_path}")

def experiment_alpha_study():
    """
    Эксперимент 2: Исследование влияния параметра alpha на профиль решения u(x).
    """
    print("\n[--->] Запуск Эксперимента 2: Исследование влияния параметра alpha...")
    N = 200
    func_id = 2  # f(x) = exp(x)
    alpha_values = [-2.0, -1.0, 0.0, 1.0, 3.0, 5.0]

    plt.figure(figsize=(8, 5.5))

    for alpha in alpha_values:
        csv_file = os.path.join(DATA_DIR, f"alpha_exp_a{alpha}.csv")
        if run_cpp_solver(N, alpha, func_id, csv_file):
            df = pd.read_csv(csv_file)
            plt.plot(df['x'], df['u_num'], label=f"$\\alpha = {alpha}$")

    plt.xlabel("Координата $x$")
    plt.ylabel("Решение $u(x)$")
    plt.title(f"Семейство решений $u(x)$ при $f(x)=e^x$ и различных $\\alpha$")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    
    fig_path = os.path.join(FIG_DIR, "alpha_effects.pdf")
    plt.savefig(fig_path, bbox_inches='tight')
    plt.savefig(os.path.join(FIG_DIR, "alpha_effects.png"), bbox_inches='tight')
    plt.close()
    print(f"[OK] График влияния alpha сохранен в: {fig_path}")

def experiment_rhs_comparison():
    """
    Эксперимент 3: Сравнение решений для различных правых частей f(x).
    """
    print("\n[--->] Запуск Эксперимента 3: Сравнение решений для разных f(x)...")
    N = 200
    alpha = 1.0
    funcs = {
        1: "const $f(x)=1$",
        2: "$f(x)=e^x$",
        3: "$f(x)=\\sin(\\pi x)$"
    }

    plt.figure(figsize=(8, 5))

    for func_id, label in funcs.items():
        csv_file = os.path.join(DATA_DIR, f"rhs_f{func_id}.csv")
        if run_cpp_solver(N, alpha, func_id, csv_file):
            df = pd.read_csv(csv_file)
            plt.plot(df['x'], df['u_num'], label=label)

    plt.xlabel("Координата $x$")
    plt.ylabel("Решение $u(x)$")
    plt.title(f"Сравнение решений для разных $f(x)$ (при $\\alpha=1.0$)")
    plt.legend()
    plt.grid(True)
    
    fig_path = os.path.join(FIG_DIR, "rhs_comparison.pdf")
    plt.savefig(fig_path)
    plt.savefig(os.path.join(FIG_DIR, "rhs_comparison.png"))
    plt.close()
    print(f"[OK] График сравнения правых частей сохранен в: {fig_path}")

def compile_latex_report():
    """Автоматическая компиляция отчета в LaTeX."""
    print("\n[--->] Запуск компиляции LaTeX отчета...")
    report_dir = "report"
    tex_file = "report.tex"
    
    if not os.path.exists(os.path.join(report_dir, tex_file)):
        print(f"[!] Файл {os.path.join(report_dir, tex_file)} не найден.")
        return

    # Проверяем наличие pdflatex
    if subprocess.run(["which", "pdflatex"], capture_output=True).returncode != 0:
        print("[!] pdflatex не установлен в системе. Установите: sudo apt install texlive-full")
        return

    # Двойной проход pdflatex для корректных ссылок и содержания
    cmd = ["pdflatex", "-interaction=nonstopmode", tex_file]
    
    print("  Проход 1/2...")
    subprocess.run(cmd, cwd=report_dir, capture_output=True)
    
    print("  Проход 2/2...")
    res = subprocess.run(cmd, cwd=report_dir, capture_output=True, text=True)
    
    pdf_path = os.path.join(report_dir, "report.pdf")
    if os.path.exists(pdf_path):
        print(f"[УСПЕХ] PDF-отчет успешно сгенерирован: {pdf_path}")
    else:
        print(f"[ERROR] Ошибка компиляции LaTeX. Проверьте лог report/report.log")

if __name__ == "__main__":
    ensure_dirs()
    
    # 0. Проверяем C++ бинарник
    if not os.path.exists(SOLVER_BIN):
        print("[!] Бинарник solver не найден. Запускаем make...")
        subprocess.run(["make"], check=True)

    # 1. Запуск расчетов и генерации графиков/таблиц
    experiment_convergence()
    experiment_alpha_study()
    experiment_rhs_comparison()

    # 2. Сборка итогового PDF-отчета
    compile_latex_report()

    print("\n=======================================================")
    print("[ГОТОВО] Весь пайплайн расчетов и сборки отчета выполнен!")
    print("=======================================================")