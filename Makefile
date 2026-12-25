test:
	mkdir -p logs
	python3 tests/test_sd_proxy.py
	python3 tests/test_visus_cli.py

.PHONY: test
