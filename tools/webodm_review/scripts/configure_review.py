"""Repeatable private review configuration; run in WebODM's manage.py shell."""
import json
from pathlib import Path
from django.conf import settings
from app.models import Basemap

backup = Path(settings.MEDIA_ROOT) / 'review-basemap-defaults-before.json'
if not backup.exists():
    backup.write_text(json.dumps(list(Basemap.objects.values('id', 'label', 'default')), indent=2))
count = Basemap.objects.filter(default=True).update(default=False)
Basemap.invalidate_cache()
print(f'Disabled {count} automatic global basemap(s); reference rasters are unchanged.')
