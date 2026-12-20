make

./solver --N 10000 --alpha 2.0 --func 0 --out testdnd

python3 scripts/run_pipeline.py
