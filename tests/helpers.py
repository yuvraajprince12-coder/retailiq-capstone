import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retailiq import cleaning, data_acquisition as acq  # noqa: E402

_CACHE = {}


def small_dataset(n=400, seed=7):
    """Raw + cleaned tables for a small synthetic dataset (cached across tests)."""
    if (n, seed) not in _CACHE:
        tmp = Path(tempfile.mkdtemp())
        acq.generate_raw_data(n, seed, tmp)
        cr, tr = acq.load_raw(tmp)
        cc, _ = cleaning.clean_customers(cr)
        tc, _ = cleaning.clean_transactions(tr, cc)
        _CACHE[(n, seed)] = (cr, tr, cc, tc)
    return _CACHE[(n, seed)]
