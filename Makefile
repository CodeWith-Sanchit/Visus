test:
	mkdir -p logs
	python3 tests/test_sd_proxy.py
	python3 tests/test_install.py
	python3 tests/test_release_workflow.py

.PHONY: test
