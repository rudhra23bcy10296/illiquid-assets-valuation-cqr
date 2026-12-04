.PHONY: run test docker-build docker-run

run:
	python -m src.main

test:
	python -m pytest -v

docker-build:
	docker build -t yubi-bond-valuation .

docker-run: docker-build
	docker run --rm yubi-bond-valuation
