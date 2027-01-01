"""Check the physical key order as each batch is read so that adjacent intervals can be processed
across batch boundaries."""
import polars as pl

from .algebra import NotAdmitted

ORDER_CONTRACT = 'ORDER_CONTRACT'
# Contract labels recorded in task metrics (leaf_ordering_contract).
KEY_ORDER = 'assumed_key_order_checked'
KEY_TIME_ORDER = 'assumed_key_time_order_checked'


class KeyOrderGuard:
    """Non-decreasing native key tuples across a stream of decoded batches.

    `columns` are the physical key columns compared natively (never as wire
    strings). With `time_column`, rows of one key must also have
    non-decreasing values of that column. Null keys violate the contract.
    """

    def __init__(self, columns, *, time_column=None):
        if not columns or len(set(columns)) != len(columns):
            raise ValueError('Distinct key columns are required')
        self.columns = list(columns)
        self.order = self.columns + ([time_column] if time_column else [])
        self.time_column = time_column
        self.last = None
        self.rows = self.batches = 0

    @property
    def last_key(self):
        """The last observed row's physical key values (the open key), or None."""
        return None if self.last is None else self.last[:len(self.columns)]

    def _violation(self, detail):
        raise NotAdmitted(ORDER_CONTRACT, f'Chunked leaf input violates the {"/".join(self.order)} order: {detail}')

    def observe(self, frame):
        """Check one batch in stream order; returns the frame unchanged."""
        self.batches += 1
        if not frame.height:
            return frame
        missing = [c for c in self.order if c not in frame.columns]
        if missing:
            raise NotAdmitted(ORDER_CONTRACT, 'Ordered columns are absent from the decoded batch: ' + ','.join(missing))
        if frame.select(pl.any_horizontal([pl.col(c).is_null() for c in self.order]).any()).item():
            self._violation(f'null ordered value in batch {self.batches - 1}')
        equal, descending = pl.lit(True), pl.lit(False)
        for name in self.order:
            descending = descending | (equal & (pl.col(name) < pl.col(name).shift(1)))
            equal = equal & (pl.col(name) == pl.col(name).shift(1))
        flags = frame.select(descending.fill_null(False).alias('d')).to_series()
        if flags.any():
            row = int(flags.arg_true()[0])
            self._violation(f'batch {self.batches - 1} row {row}: {frame.select(self.order).row(row)} '
                            f'after {frame.select(self.order).row(row - 1)}')
        first, last = frame.select(self.order).row(0), frame.select(self.order).row(-1)
        if self.last is not None and first < self.last:
            self._violation(f'batch {self.batches - 1} starts at {first} after {self.last}')
        self.last = last
        self.rows += frame.height
        return frame

    def metrics(self):
        return dict(native_order_checked_rows=self.rows, native_order_checked_batches=self.batches,
                    native_order_columns=list(self.order))
