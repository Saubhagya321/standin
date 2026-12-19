"""Attendee settings for one computer: private network only, no sign-up, no outgoing email."""
import os

from .base import *
from .db import default_database

DEBUG = False
ALLOWED_HOSTS = ["meet-api"]
DATABASES = {"default": default_database(ssl_require=False)}
# A task is acknowledged when it starts. Attendee's production setting acknowledges at the end, and Redis hands an
# unacknowledged task to another worker after an hour, which would send a second Asha into a long meeting.
CELERY_TASK_ACKS_LATE = False
CELERY_WORKER_PREFETCH_MULTIPLIER = 1
LOGGING = {"version": 1, "disable_existing_loggers": False, "handlers": {"out": {"class": "logging.StreamHandler"}},
           "root": {"handlers": ["out"], "level": os.getenv("ATTENDEE_LOG_LEVEL", "INFO")}}
