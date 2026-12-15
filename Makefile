.PHONY: run test lint format typecheck eval eval-product eval-bench check clean

run:
	uvicorn src.main:app --reload --host 0.0.0.0 --port 8000

test:
	pytest tests/ -v

# Eval regression — chạy agent qua golden dataset, judge tách generator,
# xuất eval/results/report.md (good practice #8/#9: team 002 + 008).
# Không cần API key (offline stub mode); có key là chạy LLM thật.
eval:
	python3 eval/run_eval.py

eval-strict:
	python3 eval/run_eval.py --strict

# Golden set của copilot GraspTransfer (cần LLM thật; tool chạy job không được duyệt) -> eval/results/product_report.md
eval-product:
	python3 eval/run_product_eval.py

# Benchmark độ tin cậy: mỗi case 3 lượt, so với eval/benchmark_criteria.json -> eval/results/benchmark_report.md
eval-bench:
	python3 eval/run_product_eval.py --repeat 3

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/

typecheck:
	mypy src/

check: lint format test

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .ruff_cache -exec rm -rf {} +
