# Importing each tool module registers its tools on the shared registry.
from app.tools.registry import registry  # noqa: F401
import app.tools.extract  # noqa: F401
import app.tools.fetch  # noqa: F401
import app.tools.reason  # noqa: F401
