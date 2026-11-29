"""Guards for user-supplied database connections.

"Test this connection" and "sync this table" make the SERVER connect to an address the user typed.
Unchecked, that lets a user read the app's own SQLite database (users and password hashes),
probe the internal network, or reach the cloud metadata service. So only remote PostgreSQL and
MySQL databases on public addresses are allowed.
"""
import ipaddress
import re
import socket

from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

ALLOWED_DRIVERS = {"postgresql", "postgresql+psycopg2", "mysql", "mysql+pymysql"}
CONNECT_TIMEOUT_SECONDS = 8


def validate_external_db_url(db_url: str, *, allow_private: bool = False) -> None:
    """Raise ValueError (with a message safe to show the user) unless this is an acceptable remote database."""
    try:
        url = make_url((db_url or "").strip())
    except ArgumentError:
        raise ValueError("That does not look like a valid database address.")

    if url.drivername not in ALLOWED_DRIVERS:
        raise ValueError("Only PostgreSQL and MySQL databases can be connected.")
    host = url.host
    if not host:
        raise ValueError("The database address needs a host name.")

    try:
        infos = socket.getaddrinfo(host, url.port or 0, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise ValueError("We could not find that database host. Please check the address.")

    if not allow_private:
        for info in infos:
            ip = ipaddress.ip_address(info[4][0].split("%")[0])
            if not ip.is_global:
                raise ValueError(
                    "That address is private or internal. Only databases reachable on the public internet can be connected."
                )


def safe_dataset_filename(name: str, fallback: str = "dataset") -> str:
    """A file-name stem that cannot contain path separators or leading dots."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "")).strip("._-")[:80]
    return cleaned or fallback
