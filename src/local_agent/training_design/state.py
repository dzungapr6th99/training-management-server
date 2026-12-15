"""Small durable drafts, separate from the production job database."""

from src.local_agent import memory

LOCK = memory.LOCK


def load(session_id):
    return memory.load_training(session_id)


def save(session_id, draft):
    return memory.save_training(session_id, draft)


def for_token(session_id, token):
    return memory.training_for_token(session_id, token)
