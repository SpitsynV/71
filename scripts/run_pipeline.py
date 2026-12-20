#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import time
import os
import subprocess
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re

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
def build_project():
  """Автоматическая пересборка C++ проекта через make."""
  print('[--->] Компиляция C++ проекта...')
  res = subprocess.run(['make'], capture_output=True, text=True)

  if res.returncode != 0:
    print('[ОШИБКА СБОРКИ C++]:')
    print(res.stderr)
    return False

  print('[OK] Проект успешно собран!')
  return True

def run_cpp_solver(N, alpha, func_id, csv_file):
    """
    Запускает C++ бинарник
    и извлекает точное время счета СЛАУ из C++.
    """
    cmd = [SOLVER_BIN, "--N", str(N), "--alpha", str(alpha), "--func", str(func_id), "--out", csv_file]
    
    res = subprocess.run(cmd, capture_output=True, text=True)
    
    if res.returncode != 0:
        print(f"[ОШИБКА] C++ вернул код {res.returncode} при N={N}: {res.stderr}")
        return 0.0, False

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
        
        # Получаем время, замеренное внутри C++
        time_ms, success = run_cpp_solver(N, alpha, func_id, csv_file)
        
        if success:
            df = pd.read_csv(csv_file)
            max_err = df['error'].max()
            # E(h)=||e||=||u-u*||
            # Коэффициент уменьшения ошибки E(h)/E(h/2) -> долж быть около 4.00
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

    # 1. Вывод таблицы в консоль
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

# 3. График сходимости (Log-Log Plot)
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
    )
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
def experiment_conv_bound():
    """
    Эксперимент : Проверим что граничное условие слева приблизили 2 порядком.
    """
    print("\n[--->] Запуск Эксперимента : Проверка сходимости и времени работы...")
    N_list = [10, 20, 40, 80, 160, 320, 640, 1280]
    alpha = 2.0
    func_id = 0
    results = []
    prev_error = None

    for N in N_list:
        h = 1.0 / (N + 1)
        csv_file = os.path.join(DATA_DIR, f"conv_b_N{N}.csv")
        time_ms, success = run_cpp_solver(N, alpha, func_id, csv_file)
        if (success):
                    df = pd.read_csv(csv_file)
                    max_err = df['error'].max()
                    # E(h)=||e||=||u-u*||
                    # Коэффициент уменьшения ошибки E(h)/E(h/2) -> долж быть около 4.00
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
    os.makedirs(TAB_DIR, exist_ok=True)
    tex_path = os.path.join(TAB_DIR, "convergence_bound_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
                    f.write("\\begin{table}[h!]\n\\centering\n")
                    f.write("\\caption{Исследование сходимости для краевого условия (func\\_id = 0)}\n")
                    f.write("\\label{tab:convergence_bound}\n")
                    f.write("\\begin{tabular}{|c|c|c|c|c|}\n\\hline\n")
                    f.write("$N$ & $h$ & Погрешность $\|e\|_C$ & Коэффициент $E(h)/E(h/2)$ & Время работы (мс) \\\\ \\hline\n")
                    for idx, row in df_res.iterrows():
                        ratio_str = f"{row['ratio']:.2f}" if idx > 0 else "-"
                        time_str = f"{row['time_ms']:.3f}" if row['time_ms'] >= 0.001 else "< 0.001"
                        f.write(f"{int(row['N'])} & {row['h']:.5e} & {row['max_error']:.5e} & {ratio_str} & {time_str} \\\\ \\hline\n")
                    f.write("\\end{tabular}\n\\end{table}\n")
    print(f"[OK] LaTeX-таблица сохранена в: {tex_path}")
        
    
    
    
def experiment_alpha_linearity():
  """Эксперимент: Проверка линейной зависимости решения u(x) от параметра alpha.

  Проверяется суперпозиция: u(x; alpha) == (1 - alpha)*u(x; 0) +
  alpha*u(x; 1).
  """
  print(
      "\n[--->] Запуск Эксперимента: Проверка линейности по параметру"
      " alpha..."
  )
  N = 1000
  func_id = 2  # f(x) = exp(x)

  # 1. Базовые решения при alpha = 0.0 и alpha = 1.0
  file_a0 = os.path.join(DATA_DIR, f"linearity_N{N}_a0.csv")
  file_a1 = os.path.join(DATA_DIR, f"linearity_N{N}_a1.csv")

  run_cpp_solver(N, 0.0, func_id, file_a0)
  run_cpp_solver(N, 1.0, func_id, file_a1)

  df_0 = pd.read_csv(file_a0)
  df_1 = pd.read_csv(file_a1)

  # 2. Набор тестовых значений alpha для проверки линейности
  test_alphas = [-2.0, 0.5, 2.0]
  more_alphas= [-3.0,-2.0,-1.0,-0.5,0.0,0.5,1.0,2.0,3.0]

  plt.figure(figsize=(11, 4.5))

  # График 1 (слева): Зависимость u(x_0) от alpha в 3 фиксированных точках x
  plt.subplot(1, 2, 1)
  x_targets = [0.25, 0.50, 0.75]
  all_alphas = sorted([0.0, 1.0] + test_alphas+more_alphas)

  for x_t in x_targets:
    u_vals = []
    for a in all_alphas:
      csv_file = os.path.join(DATA_DIR, f"linearity_N{N}_a{a}.csv")
      if not os.path.exists(csv_file):
        run_cpp_solver(N, a, func_id, csv_file)
      df = pd.read_csv(csv_file)
      idx = (df['x'] - x_t).abs().idxmin()
      u_vals.append(df.loc[idx, 'u_num'])

    # СЫРАЯ F-СТРОКА fr"..."
    plt.plot(
        all_alphas,
        u_vals,
        'o--',
        label=fr'$x = {x_t:.2f}$',
        linewidth=1.5,
        markersize=5,
    )

  plt.xlabel(r'Параметр $\alpha$')
  plt.ylabel(r'Значение $u(x_0, \alpha)$')
  plt.title(r'Линейность $u(x_0)$ по $\alpha$ в точках $x_0$')
  plt.grid(True, ls=':')
  plt.legend()

    # График 2 (справа): знаковая невязка суперпозиции, умноженная на 10^9
  plt.subplot(1, 2, 2)
  max_errors = []
  SCALE = 1e9

  for a in test_alphas:
    csv_file = os.path.join(DATA_DIR, f"linearity_N{N}_a{a}.csv")
    if not os.path.exists(csv_file):
      run_cpp_solver(N, a, func_id, csv_file)
    df_test = pd.read_csv(csv_file)

    # Дискретная суперпозиция и знаковая невязка
    u_pred = (1.0 - a) * df_0['u_num'] + a * df_1['u_num']
    signed_err = df_test['u_num'] - u_pred
    max_err = signed_err.abs().max()
    max_errors.append(max_err)

    plt.plot(
        df_test['x'],
        signed_err * SCALE,
        label=fr'$\alpha={a}$ (max: {max_err:.1e})',
        linewidth=0.8,
    )

  plt.axhline(0.0, color='k', linewidth=0.5)
  plt.xlabel(r'Координата $x$')
  plt.ylabel(r'$(u_{\mathrm{числ}} - u_{\mathrm{теор}})\cdot 10^{9}$')
  plt.title(r'Невязка принципа суперпозиции')
  plt.grid(True, ls=':')
  plt.legend(fontsize=8)

  fig_path = os.path.join(FIG_DIR, 'alpha_linearity.pdf')
  plt.savefig(fig_path, bbox_inches='tight')
  plt.savefig(
      os.path.join(FIG_DIR, 'alpha_linearity.png'), bbox_inches='tight'
  )
  plt.close()

  print(
      f'[OK] График линейности сохранен в: {fig_path} (Макс. погрешность:'
      f' {max(max_errors):.2e})'
  )

def experiment_alpha_study():
    """
    Эксперимент 2: Исследование влияния параметра alpha на профиль решения u(x).
    """
    print("\n[--->] Запуск Эксперимента 2: Исследование влияния параметра alpha...")
    N = 1000
    func_id = 2  # f(x) = exp(x)
    alpha_values = [-2.0, -1.0,-0.1, 0.0,0.1, 1.0, 3.0, 5.0]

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
    df0 = pd.read_csv("data/alpha_exp_a0.0.csv")
    print("Минимум u(x) при alpha=0:", df0["u_num"].min())
    print("Максимум u(x) при alpha=0:", df0["u_num"].max())

def experiment_rhs_comparison(alpha=0.0):
  """Эксперимент 3: Сравнение решений для различных правых частей f(x)."""
  print(
      f"\n[--->] Запуск Эксперимента 3: Сравнение решений для разных f(x)"
      f" (alpha={alpha})..."
  )
  N = 1000

  # 1. Группа 1: Гладкие и полиномиальные правые части
  funcs_smooth = {
      1: r"$f(x)=1$",
      2: r"$f(x)=e^x$",
      7: r"$f(x)=e^{-x}$",
      4: r"$f(x)=x^5 + \dots$",
  }

  # 2. Группа 2: Осциллирующие и модулированные правые части
  funcs_osc = {
      3: r"$f(x)=\sin(\pi x)$",
      5: r"$f(x)=\sin(5\pi x)$",
      6: r"$f(x)=e^x \sin(5\pi x)$",
  }

  # Создаем вертикальную фигуру (2 строки, 1 колонка)
  fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 10))

  # --- Верхний график (а): Гладкие функции ---
  for func_id, label in funcs_smooth.items():
    csv_file = os.path.join(DATA_DIR, f"rhs_N{N}_f{func_id}.csv")
    _, ok = run_cpp_solver(N, alpha, func_id, csv_file)
    if ok:
      df = pd.read_csv(csv_file)
      ax1.plot(df["x"], df["u_num"], label=label, linewidth=1.8)

  ax1.set_xlabel(r"Координата $x$")
  ax1.set_ylabel(r"Решение $u(x)$")
  ax1.set_title(r"а) Гладкие и полиномиальные правые части $f(x)$")
  ax1.grid(True, ls=":")
  ax1.legend(loc="upper left")

  # --- Нижний график (б): Осциллирующие функции ---
  for func_id, label in funcs_osc.items():
    csv_file = os.path.join(DATA_DIR, f"rhs_N{N}_f{func_id}.csv")
    _, ok = run_cpp_solver(N, alpha, func_id, csv_file)
    if ok:
      df = pd.read_csv(csv_file)
      ax2.plot(df["x"], df["u_num"], label=label, linewidth=1.8)

  ax2.set_xlabel(r"Координата $x$")
  ax2.set_ylabel(r"Решение $u(x)$")
  ax2.set_title(r"б) Осциллирующие и модулированные правые части $f(x)$")
  ax2.grid(True, ls=":")
  ax2.legend(loc="upper left")

  plt.tight_layout()

  fig_path = os.path.join(FIG_DIR, "rhs_comparison.pdf")
  plt.savefig(fig_path, bbox_inches="tight")
  plt.savefig(os.path.join(FIG_DIR, "rhs_comparison.png"), bbox_inches="tight")
  plt.close()
  print(
      "[OK] Вертикальный график сравнения правых частей сохранен в:"
      f" {fig_path}"
  )
####
##
def experiment_alpha_continuity():
  """Тест 'продолжения по параметру': семейство решений при разных alpha. Должна быть непр завис"""
  print("\n[--->] Запуск теста: Продолжение по параметру alpha...")
  N = 1000
  func_id = 2  # Например, f(x) = e^x
  alpha_values = [-1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0]

  plt.figure(figsize=(8, 5))

  for alpha in alpha_values:
    csv_file = os.path.join(DATA_DIR, f"continuation_a{alpha}.csv")
    solve_time, ok = run_cpp_solver(N, alpha, func_id, csv_file)
    if ok:
      df = pd.read_csv(csv_file)
      plt.plot(df["x"], df["u_num"], label=rf"$\alpha = {alpha}$", linewidth=1.5)

  plt.xlabel(r"Координата $x$")
  plt.ylabel(r"Решение $u(x)$")
  plt.title(
      r"Семейство решений при продолжении по параметру $\alpha$ ($f(x)=e^x$)"
  )
  plt.legend()
  plt.grid(True, ls=":")

  fig_path = os.path.join(FIG_DIR, "alpha_continuation.pdf")
  plt.savefig(fig_path, bbox_inches="tight")
  plt.close()
  print(f"[OK] График продолжения по параметру сохранен в: {fig_path}")

def compile_latex_report():
    """Автоматическая компиляция отчета в LaTeX."""
    print("\n[--->] Запуск компиляции LaTeX отчета...")
    report_dir = "report"
    tex_file = "report.tex"
    
    if not os.path.exists(os.path.join(report_dir, tex_file)):
        print(f"[!] Файл {os.path.join(report_dir, tex_file)} не найден.")
        return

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
    ensure_dirs()#проверить директории
    build_project() ##сборка здесь ???
    # 0. Проверяем C++ бинарник
    if not os.path.exists(SOLVER_BIN):
        print("[!] Бинарник solver не найден. Запускаем make...")
        subprocess.run(["make"], check=True)

    # 1. Запуск расчетов и генерации графиков/таблиц
    experiment_convergence()
    experiment_conv_bound()
    experiment_alpha_linearity()
    experiment_alpha_study()
    experiment_rhs_comparison()

    # 2. Сборка PDF-отчета
    compile_latex_report()

    print("\n=======================================================")
    print("[ГОТОВО] Весь пайплайн расчетов и сборки отчета выполнен!")
    print("=======================================================")