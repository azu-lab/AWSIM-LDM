import csv
import pathlib


class CsvLog:
    def __init__(self, path: pathlib.Path | None, columns: list[str]):
        self._file = None
        self._writer = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("w", newline="", buffering=1)
            self._writer = csv.writer(self._file)
            self._writer.writerow(columns)

    def write(self, row: list) -> None:
        if self._writer is not None:
            self._writer.writerow(row)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()


def log_path(log_dir: str, name: str) -> pathlib.Path | None:
    return pathlib.Path(log_dir) / name if log_dir else None
