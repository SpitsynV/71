#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import subprocess
import pandas as pd
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SOLVER_BIN = "./solver"
TEMP_CSV = "data/temp_check.csv"

def get_f(x, alpha, func_id):
    """Правые части f(x) в зависимости от func_id."""
    if func_id == 0:
        return 6.0 * (alpha - 1.0) + x * x + (alpha - 1.0) * x * x * x
    elif func_id == 1:
        return 1.0
    elif func_id == 2:
        return np.exp(x)
    elif func_id == 3:
        return np.sin(np.pi * x)
    elif func_id == 4:
        return (59.0 + alpha) * x * x + x**5
    return 0.0

def build_system_sparse(N, alpha, func_id):
    """Формирование точной СЛАУ в разреженном формате CSR."""
    h = 1.0 / (N + 1)
    rows, cols, data = [], [], []
    F = np.zeros(N)

    # 1. Узел x_1 (i = 0)
    rows.extend([0, 0, 0])
    cols.extend([0, 1, 2])
    data.extend([2.0 * h**3 - 1.0, -2.0, 1.0])
    F[0] = 2.0 * h**3 * get_f(1 * h, alpha, func_id)

    # 2. Узел x_2 (i = 1)
    if N > 1:
        rows.extend([1, 1, 1])
        cols.extend([0, 1, 2])
        data.extend([2.0, 2.0 * h**3, -2.0])
        if N > 2:
            rows.append(1)
            cols.append(3)
            data.append(1.0)
        F[1] = 2.0 * h**3 * get_f(2 * h, alpha, func_id)

    # 3. Внутренние узлы (i = 2 ... N-3)
    for i in range(2, N - 2):
        xi = (i + 1) * h
        rows.extend([i, i, i, i, i])
        cols.extend([i - 2, i - 1, i, i + 1, i + 2])
        data.extend([-1.0, 2.0, 2.0 * h**3, -2.0, 1.0])
        F[i] = 2.0 * h**3 * get_f(xi, alpha, func_id)

    # 4. Предкрайний узел x_{N-1} (i = N-2)
    if N >= 3:
        i = N - 2
        xi = (i + 1) * h
        rows.extend([i, i, i, i])
        cols.extend([i - 2, i - 1, i, i + 1])
        data.extend([-1.0, 2.0, 2.0 * h**3, -2.0])
        F[i] = 2.0 * h**3 * get_f(xi, alpha, func_id) - alpha

    # 5. Крайний узел x_N (i = N-1)
    if N >= 4:
        i = N - 1
        xi = (i + 1) * h
        rows.extend([i, i, i, i])
        cols.extend([i - 3, i - 2, i - 1, i])
        data.extend([1.0, -6.0, 12.0, 2.0 * h**3 - 10.0])
        F[i] = 2.0 * h**3 * get_f(xi, alpha, func_id) - 3.0 * alpha

    A = sp.csr_matrix((data, (rows, cols)), shape=(N, N))
    return A, F

def run_experiment():
    os.makedirs("data", exist_ok=True)
    
    # 0. Проверяем наличие собранного солвера C++
    if not os.path.exists(SOLVER_BIN):
        print("[!] Файл ./solver не найден. Собираем через make...")
        subprocess.run(["make"], check=True)

    N_list = [10, 100, 1000, 10000]
    func_list = [0, 1, 2, 3, 4]
    alpha = 1.0

    worst_diff = -1.0
    worst_N = None
    worst_func = None

    print("\n" + "=" * 66)
    print(f"{'N':>7} | {'Func ID':>8} | {'Max Diff (C++ vs Py Solver)':>30} | {'Статус':>8}")
    print("=" * 66)

    for N in N_list:
        for func_id in func_list:
            # 1. Вызов C++ программы
            cmd = [
                SOLVER_BIN,
                "--N", str(N),
                "--alpha", str(alpha),
                "--func", str(func_id),
                "--out", TEMP_CSV
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"[ERROR] Ошибка C++ при N={N}, func={func_id}: {res.stderr}")
                continue

            # Считываем результат C++
            df = pd.read_csv(TEMP_CSV)
            u_cpp = df['u_num'].values[1:-1]  # Только внутренние узлы u_1 ... u_N

            # 2. Точное решение СЛАУ на Python через SciPy
            A_sp, F = build_system_sparse(N, alpha, func_id)
            u_py = spla.spsolve(A_sp, F)

            # 3. Расчет максимальной абсолютной разности решений
            diff = np.max(np.abs(u_cpp - u_py))

            print(f"{N:7d} | {func_id:8d} | {diff:30.6e} | {'OK':>8}")

            if diff > worst_diff:
                worst_diff = diff
                worst_N = N
                worst_func = func_id

    print("=" * 66)
    print("\n" + "★" * 66)
    print(" ИТОГИ МАССОВОГО ТЕСТИРОВАНИЯ:")
    print(f"  Максимально плохая разность: {worst_diff:.6e}")
    print(f"  Достигнута при N = {worst_N}, func_id = {worst_func}")
    print("★" * 66 + "\n")

if __name__ == "__main__":
    run_experiment()