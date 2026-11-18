"""Compatibility entrypoint for Uvicorn.

Allows both:
  - uvicorn backend.api:app
  - uvicorn backend.app:app
"""

from backend.api import app
