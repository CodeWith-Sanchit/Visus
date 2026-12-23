.PHONY: test

test:
	mkdir -p logs && python3 tests/test_sd_proxy.py
