import os

from celery import Celery
from worker.redis_url import broker_url, clean_redis_url, with_database

BROKER_URL = broker_url()
RESULT_URL = clean_redis_url(os.environ.get("CELERY_RESULT_BACKEND")) or with_database(BROKER_URL, 1)
os.environ["CELERY_BROKER_URL"] = BROKER_URL
os.environ["CELERY_RESULT_BACKEND"] = RESULT_URL

celery_app = Celery(
    "deeptrace",
    broker=BROKER_URL,
    backend=RESULT_URL,
    include=["worker.tasks"],
)

celery_app.conf.update(
    broker_url               = BROKER_URL,
    result_backend           = RESULT_URL,

    task_serializer          = "json",
    result_serializer        = "json",
    accept_content           = ["json"],

    task_soft_time_limit     = 600,
    task_time_limit          = 660,
    result_expires           = 3600,

    task_acks_late           = True,
    task_reject_on_worker_lost = True,
    worker_prefetch_multiplier = 1,

    task_routes = {
        "worker.tasks.analyse_video": {"queue": "video"},
    },

    result_chord_join_timeout = 30,
)
