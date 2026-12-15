
import redis
from celery import Celery


# Use Memurai instead of the old Redis 3.2 server.
REDIS_URL = "redis://localhost:6380/0"

# Redis client configured for RESP2 compatibility.
redis_client = redis.Redis.from_url(
    REDIS_URL,
    protocol=2,
    decode_responses=True,
)

celery_app = Celery(
    "documind",
    broker=REDIS_URL,
    backend=REDIS_URL,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Kolkata",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    imports=(
    "app.tasks.test_tasks",
    "app.tasks.document_tasks",
),
)
