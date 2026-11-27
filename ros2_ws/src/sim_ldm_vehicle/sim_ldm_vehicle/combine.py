import dataclasses


@dataclasses.dataclass(frozen=True)
class CategoryRow:
    category: str
    t_recv_us: int
    record: dict
    row_bytes: int


@dataclasses.dataclass
class Unit:

    stamp: tuple[int, int]
    rows: dict[str, CategoryRow]
    t_first_us: int
    t_ready_us: int | None = None
    complete: bool = False

    def row(self, category: str) -> CategoryRow | None:
        return self.rows.get(category)

    @property
    def row_bytes(self) -> int:
        return sum(r.row_bytes for r in self.rows.values())

    def objects(self, categories: tuple[str, ...]) -> list[dict]:
        return [o for c in categories if c in self.rows for o in self.rows[c].record["OBJECTS"]]


def stamp_of(record: dict) -> tuple[int, int]:
    sim_time = record["SIM_TIME"]
    return int(sim_time["SEC"]), int(sim_time["NANOSEC"])


class RowCombiner:
    def __init__(self, categories: tuple[str, ...], timeout_us: int):
        if not categories or len(set(categories)) != len(categories):
            raise ValueError(f"categories must be distinct and not empty: {categories!r}")
        if timeout_us < 0:
            raise ValueError(f"timeout_us must not be negative: {timeout_us}")
        self.categories = tuple(categories)
        self.timeout_us = timeout_us
        self._pending: dict[tuple[int, int], Unit] = {}
        self._newest_emitted: tuple[int, int] | None = None
        self.late_rows = 0
        self.duplicate_rows = 0

    def add(self, category: str, t_recv_us: int, record: dict, row_bytes: int) -> list[Unit]:
        if category not in self.categories:
            raise ValueError(f"unknown category: {category!r}")
        stamp = stamp_of(record)
        if self._newest_emitted is not None and stamp <= self._newest_emitted:
            self.late_rows += 1
            return []
        unit = self._pending.get(stamp)
        if unit is None:
            unit = self._pending[stamp] = Unit(stamp, {}, t_recv_us)
        if category in unit.rows:
            self.duplicate_rows += 1
            return []
        unit.rows[category] = CategoryRow(category, t_recv_us, record, row_bytes)
        if len(unit.rows) < len(self.categories):
            return []
        unit.complete = True
        return self._emit_through(stamp, t_recv_us)

    def expire(self, now_us: int) -> list[Unit]:
        due = [s for s, u in self._pending.items() if u.t_first_us + self.timeout_us <= now_us]
        return self._emit_through(max(due), now_us) if due else []

    def next_deadline_us(self) -> int | None:
        if not self._pending:
            return None
        return min(u.t_first_us for u in self._pending.values()) + self.timeout_us

    def flush(self, now_us: int) -> list[Unit]:
        if not self._pending:
            return []
        return self._emit_through(max(self._pending), now_us)

    def _emit_through(self, stamp: tuple[int, int], now_us: int) -> list[Unit]:
        out = []
        for s in sorted(k for k in self._pending if k <= stamp):
            unit = self._pending.pop(s)
            if unit.t_ready_us is None:
                unit.t_ready_us = max(r.t_recv_us for r in unit.rows.values()) if unit.complete else now_us
            out.append(unit)
        if out:
            self._newest_emitted = out[-1].stamp
        return out
