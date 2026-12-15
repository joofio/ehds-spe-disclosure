"""Pre-registration hash check (spec 6.6). Every run script calls check_hash() first."""
import hashlib
from . import RESULTS

FROZEN = RESULTS / "PREREG_ehds.md"
HASHFILE = RESULTS / "PREREG_ehds.sha256"
LITERAL = "ef942746e6fdd408cc201f8696d8b261f716d5eeef39d633519c863c22101023"


def sha256(path=FROZEN) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def check_hash(frozen=FROZEN, hashfile=HASHFILE, literal=LITERAL) -> str:
    h = sha256(frozen)
    recorded = open(hashfile).read().split()[0]
    if h != recorded or h != literal:
        raise SystemExit(f"PREREG hash mismatch: computed {h[:12]}, file {recorded[:12]}, literal {literal[:12]}; refusing to run")
    return h
