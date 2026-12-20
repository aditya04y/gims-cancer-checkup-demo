"""transcript2record: diarized Hindi clinical interview → schema-valid JSON record."""
from .pipeline import Options, run

__all__ = ["run", "Options"]
__version__ = "1.0.0"
