.PHONY: install demo eval test api mcp notebook gifs

install:
	pip install -r requirements-dev.txt && pip install -e .

demo:
	python -m production_agent_platform.cli demo

eval:
	python -m production_agent_platform.cli eval

test:
	python -m pytest tests/ -q

api:
	uvicorn production_agent_platform.api:app --reload

mcp:
	python -m production_agent_platform.mcp_server

notebook:
	python scripts/build_notebook.py

gifs:
	python scripts/make_readme_gifs.py
