#!/bin/bash
source .venv/bin/activate
.venv/bin/python -m uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
