.PHONY: run test docker-build docker-run local local-test

run: docker-run

test: docker-build
	docker run --rm yubi-bond-valuation pytest -v

docker-build:
	docker build -t yubi-bond-valuation .

docker-run: docker-build
	docker run --rm yubi-bond-valuation

local:
	python -m src.main

local-test:
	python -m pytest -v
