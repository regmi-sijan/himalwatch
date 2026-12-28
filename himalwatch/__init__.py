"""Himal Watch: five agents that find, photograph and study Nepal's glaciers and glacial lakes."""
__version__ = "0.8.0"

# Networks with their own security certificate (many offices, universities and cloud workspaces) announce it here.
# The picture reader brings its own list and would not look, so it is told before it is loaded.
import os as _os
for _name in ("CURL_CA_BUNDLE", "SSL_CERT_FILE"):
    if _os.path.isfile(_os.environ.get(_name, "")):
        _os.environ["GDAL_CURL_CA_BUNDLE"] = _os.environ[_name]
        break
