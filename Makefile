.PHONY: run test docker-build docker-run local local-test

run: docker-build
	docker run --rm -v "$(CURDIR)/input:/app/input" -v "$(CURDIR)/outputs:/app/outputs" yubi-asset-valuation

test: docker-build
	docker run --rm yubi-asset-valuation pytest -v

docker-build:
	docker build -t yubi-asset-valuation .

docker-run: run

local:
	python -m src.main --auto-input && python -m pytest -v

local-test:
	python -m pytest -v
