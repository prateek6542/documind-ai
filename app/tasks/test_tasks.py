
from app.celery_app import celery_app


@celery_app.task(name="app.tasks.test_tasks.add")
def add_numbers(a: int, b: int) -> int:
    """A simple task to verify Celery worker execution."""
    return a + b
