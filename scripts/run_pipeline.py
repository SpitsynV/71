#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import time
import os
import subprocess
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re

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


def run_cpp_solver(N, alpha, func_id, csv_file):
    """
    Запускает C++ бинарник с захватом вывода (без мусора в консоли)
    и извлекает точное время счета СЛАУ из stdout C++ ядра.
    """
    cmd = [SOLVER_BIN, "--N", str(N), "--alpha", str(alpha), "--func", str(func_id), "--out", csv_file]
    
    # capture_output=True полностью глушит выводы C++ в консоль
    res = subprocess.run(cmd, capture_output=True, text=True)
    
    if res.returncode != 0:
        print(f"[ОШИБКА] C++ вернул код {res.returncode} при N={N}: {res.stderr}")
        return 0.0, False

    # Парсим значение res.solve_time_ms из консольного вывода C++
    match = re.search(r"Время счета СЛАУ\s*=\s*([\d\.]+)\s*ms", res.stdout)
    solve_time_ms = float(match.group(1)) if match else 0.0

    return solve_time_ms, True



def experiment_convergence():
    """
    Эксперимент 1: Исследование сходимости O(h^2) и измерение времени C++ ядра.
    """
    print("\n[--->] Запуск Эксперимента 1: Проверка сходимости и времени работы...")
    N_list = [10, 20, 40, 80, 160, 320, 640, 1280]
    alpha = 1.0
    func_id = 4

    results = []
    prev_error = None

    for N in N_list:
        h = 1.0 / (N + 1)
        csv_file = os.path.join(DATA_DIR, f"conv_N{N}.csv")
        
        # Получаем время, замеренное внутри C++ ядра
        time_ms, success = run_cpp_solver(N, alpha, func_id, csv_file)
        
        if success:
            df = pd.read_csv(csv_file)
            max_err = df['error'].max()
            
            # Коэффициент уменьшения ошибки E(h)/E(h/2) -> стремится к 4.00
            ratio = (prev_error / max_err) if (prev_error is not None and max_err > 0) else 0.0

            results.append({
                'N': N,
                'h': h,
                'max_error': max_err,
                'ratio': ratio,
                'time_ms': time_ms
            })
            prev_error = max_err

    df_res = pd.DataFrame(results)

    # 1. Вывод чистой таблицы в консоль
    print("\n--- Таблица сходимости (func_id = 4) ---")
    print(f"{'N':>6} | {'h':>12} | {'Max Error':>14} | {'Ratio':>8} | {'Время C++ (мс)':>14}")
    print("-" * 62)
    for idx, row in df_res.iterrows():
        ratio_str = f"{row['ratio']:8.2f}" if idx > 0 else "       -"
        time_str = f"{row['time_ms']:14.3f}" if row['time_ms'] >= 0.001 else "        < 0.001"
        print(f"{int(row['N']):6d} | {row['h']:12.6e} | {row['max_error']:14.6e} | {ratio_str} | {time_str}")

    # 2. Сохранение таблицы в LaTeX
    os.makedirs(TAB_DIR, exist_ok=True)
    tex_path = os.path.join(TAB_DIR, "convergence_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[h!]\n\\centering\n")
        f.write("\\caption{Исследование сходимости разностной схемы и времени счета на тестовой задаче (func\\_id = 4)}\n")
        f.write("\\label{tab:convergence}\n")
        f.write("\\begin{tabular}{|c|c|c|c|c|}\n\\hline\n")
        f.write("$N$ & $h$ & Погрешность $\|e\|_C$ & Коэффициент $E(h)/E(h/2)$ & Время работы (мс) \\\\ \\hline\n")
        for idx, row in df_res.iterrows():
            ratio_str = f"{row['ratio']:.2f}" if idx > 0 else "-"
            time_str = f"{row['time_ms']:.3f}" if row['time_ms'] >= 0.001 else "< 0.001"
            f.write(f"{int(row['N'])} & {row['h']:.5e} & {row['max_error']:.5e} & {ratio_str} & {time_str} \\\\ \\hline\n")
        f.write("\\end{tabular}\n\\end{table}\n")
    print(f"[OK] LaTeX-таблица сохранена в: {tex_path}")

# 3. График сходимости в двойном логарифмическом масштабе (Log-Log Plot)
    plt.figure(figsize=(7, 5), dpi=300)

    h_vals = df_res['h'].values
    err_vals = df_res['max_error'].values

    # Численная погрешность
    plt.loglog(
        h_vals,
        err_vals,
        'o-',
        color='#1f77b4',
        linewidth=2,
        markersize=5,
        label=r'Численная погрешность $\|u - u_h\|_C$',
    )

    #теоретическая прямая O(h^2): E = C * h^2
    err_ref = (err_vals[0]) * (h_vals / h_vals[0]) ** 2
    plt.loglog(
        h_vals,
        err_ref,
        'k--',
        linewidth=1.5,
        color="#df0d0d",
        label=r'Теоретический порядок $O(h^2)$',
    )

    plt.xlabel(r'Шаг сетки $h$', fontsize=11)
    plt.ylabel(
        r'Максимальная погрешность $\|e\|_C$', fontsize=11
    )  # Вернули стандартную вертикальную подпись
    plt.title(
        r'Зависимость погрешности от шага сетки $h$', fontsize=12, pad=10
    )

    plt.grid(True, which='major', linestyle='-', alpha=0.4, color='#888888')
    plt.grid(True, which='minor', linestyle=':', alpha=0.2, color='#aaaaaa')
    plt.legend(
        fontsize=10,
        loc='upper left',
        frameon=True,
        facecolor='white',
        framealpha=0.9,
    )

    plt.tight_layout()

    os.makedirs(FIG_DIR, exist_ok=True)
    fig_path = os.path.join(FIG_DIR, 'convergence_plot.pdf')
    plt.savefig(fig_path)
    plt.savefig(os.path.join(FIG_DIR, 'convergence_plot.png'))
    plt.close()
    print(f'[OK] График сохранен в: {fig_path}')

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

def experiment_rhs_comparison(alpha=0.0):
  """Эксперимент 3: Сравнение решений для различных правых частей f(x)."""
  print(
      f"\n[--->] Запуск Эксперимента 3: Сравнение решений для разных f(x)"
      f" (alpha={alpha})..."
  )
  N = 200
  funcs = {1: "$f(x)=1$", 2: "$f(x)=e^x$", 3: "$f(x)=\\sin(\\pi x)$"}

  plt.figure(figsize=(8, 5))

  for func_id, label in funcs.items():
    csv_file = os.path.join(DATA_DIR, f"rhs_f{func_id}.csv")
    if run_cpp_solver(N, alpha, func_id, csv_file):
      df = pd.read_csv(csv_file)
      plt.plot(df["x"], df["u_num"], label=label)

  plt.xlabel("Координата $x$")
  plt.ylabel("Решение $u(x)$")

  # Используем rf"..." для подстановки переменной {alpha} и поддержки LaTeX \alpha
  plt.title(rf"Сравнение решений для разных $f(x)$ (при $\alpha = {alpha}$)")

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
    res = subprocess.run(cmd, cwd=report_dir, capture_output=True, text=True, errors="replace")
    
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