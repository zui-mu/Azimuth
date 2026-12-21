"""Bind task inputs independently of the candidate pose archive."""
from azimuth.core.intent_record import BoundIntent, declaration


def bind(raw, expected, furniture_id, template_sha256, mesh_digest, surfaces_digest):
    record = BoundIntent(raw, expected, furniture_id, template_sha256, mesh_digest, surfaces_digest)
    declaration(record)
    return record
