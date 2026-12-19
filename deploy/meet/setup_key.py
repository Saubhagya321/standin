"""Gives Standin its key to the private Attendee server. Only the key's hash is stored there. Safe to run again."""
import hashlib
import os

import django

django.setup()

from accounts.models import Organization  # noqa: E402
from bots.models import ApiKey, Project  # noqa: E402

org = Organization.objects.filter(name="standin").first() or Organization.objects.create(name="standin")
project = Project.objects.filter(organization=org, name="standin").first() or Project.objects.create(organization=org, name="standin", concurrent_bots_limit_override=1)
digest = hashlib.sha256(os.environ["ATTENDEE_KEY"].encode()).hexdigest()
ApiKey.objects.filter(project=project).exclude(key_hash=digest).delete()
ApiKey.objects.get_or_create(key_hash=digest, defaults={"project": project, "name": "standin"})
print("Attendee key ready")
