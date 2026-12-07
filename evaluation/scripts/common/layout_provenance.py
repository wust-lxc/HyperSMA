"""Resolve historical paths while preserving the immutable initial migration."""

import hashlib
import json
import marshal
from pathlib import Path
from zipfile import ZipFile


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def migration(root):
    path = Path(root) / "benchmark/docs/layout_migration.json"
    return json.loads(path.read_text()) if path.exists() else {"moves": {}, "rewritten_files": {}}


def adjustments(root):
    path = Path(root) / "benchmark/docs/layout_adjustments.json"
    return json.loads(path.read_text()) if path.exists() else {}


def data_migration(root):
    path = Path(root) / "data/index/layout_migration.json"
    return json.loads(path.read_text()) if path.exists() else {}


def data_adjustments(root):
    path = Path(root) / "data/index/layout_adjustments.json"
    if not path.exists():
        return {}
    record = json.loads(path.read_text())
    if record["initial_migration_sha256"] != sha256(Path(root) / "data/index/layout_migration.json"):
        raise RuntimeError("Initial data migration audit changed")
    return record


def archived_file_sha256(root, recorded):
    """Hash the preserved member of a relocated historical file."""
    item = data_adjustments(root).get("archived_files", {}).get(Path(recorded).as_posix())
    if item is None:
        return None
    digest = hashlib.sha256()
    with ZipFile(Path(root) / item["zip"]) as archive, archive.open(item["member"]) as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def figure_migration(root):
    path = Path(root) / "figure/04_绘图工作文件/索引/目录迁移.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def paper_experiment_relocation(root):
    path = Path(root) / "data/index/paper_experiment_relocation.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def clustering_source_layout(root):
    path = Path(root) / "data/index/clustering_source_layout.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

def _mapped(relative, files, directories):
    if relative in files:
        return files[relative]
    for old, new in sorted(directories.items(), key=lambda item: -len(item[0])):
        if relative == old or relative.startswith(old + "/"):
            return new + relative[len(old):]
    return relative


def resolve_recorded_path(root, recorded):
    root = Path(root).resolve()
    path = Path(recorded)
    if path.is_absolute():
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            return path
    else:
        relative = path.as_posix()
    record = migration(root)
    changes = adjustments(root)
    directories = {**record.get("directory_moves", {}), **changes.get("directory_moves", {})}
    relative = _mapped(relative, record["moves"], directories)
    later = data_migration(root)
    relative = _mapped(relative, {**later.get("moves", {}), **later.get("duplicate_aliases", {})},
                       {**later.get("directory_moves", {}), **later.get("directory_aliases", {})})
    result_layout = changes.get("result_layout", {})
    relative = _mapped(relative, result_layout.get("file_moves", {}), result_layout.get("directory_moves", {}))
    clustering = clustering_source_layout(root)
    relative = _mapped(relative, clustering.get("file_moves", {}), clustering.get("directory_moves", {}))
    figures = figure_migration(root)
    relative = _mapped(relative, figures.get("moves", {}), figures.get("directory_moves", {}))
    figure_aliases = root / "figure/04_绘图工作文件/索引/保留图件映射.json"
    if figure_aliases.is_file():
        relative = _mapped(relative, json.loads(figure_aliases.read_text(encoding="utf-8")), {})
    if relative == "HyperMOA" or relative.startswith("HyperMOA/"):
        paths = paper_experiment_relocation(root).get("directory_moves", {})
        relative = _mapped(relative, {}, paths)
    historical_moves = data_adjustments(root).get("historical_moves", {})
    relative = _mapped(relative, historical_moves.get("files", {}), historical_moves.get("directories", {}))
    return root / relative


def verify_recorded_code(root, recorded, expected):
    resolved = resolve_recorded_path(root, recorded)
    actual = sha256(resolved)
    if actual == expected:
        return
    relative = str(resolved.relative_to(root))
    edges = []
    for record in (migration(root), data_migration(root), figure_migration(root)):
        for key, rewrite in record.get("rewritten_files", {}).items():
            if resolve_recorded_path(root, key) == resolved:
                edges.append((rewrite["source_sha256"], rewrite["current_sha256"]))
    benchmark_adjustment = adjustments(root)
    for record in (benchmark_adjustment, benchmark_adjustment.get("result_layout", {}),
                   data_adjustments(root), paper_experiment_relocation(root), clustering_source_layout(root)):
        for update_group in ("previous_updates", "updates"):
            for key, update in record.get(update_group, {}).items():
                if resolve_recorded_path(root, key) == resolved:
                    edges.append((update["before_sha256"], update["after_sha256"]))
    reachable = {expected}
    for _ in range(len(edges)):
        reachable.update(after for before, after in edges if before in reachable)
    if actual in reachable:
        return
    raise RuntimeError(f"Recorded code changed outside the recorded layout migration: {recorded}")


def verify_protected_file(root, recorded, expected, protected):
    """Preserve data hashes; check migrated source and its regenerated bytecode."""
    path = resolve_recorded_path(root, recorded)
    if not path.exists():
        archived = archived_file_sha256(root, recorded)
        if archived is not None:
            if archived != expected:
                raise RuntimeError(f"Archived scientific file changed: {recorded}")
            return
    if sha256(path) == expected:
        return
    if path.suffix == ".py":
        verify_recorded_code(root, recorded, expected)
        return
    if path.suffix == ".pyc" and path.parent.name == "__pycache__":
        old = Path(recorded)
        source = old.parent.parent / (old.name.split(".")[0] + ".py")
        expected_source = protected.get(str(source))
        if expected_source is None:
            raise RuntimeError(f"Regenerated cache has no protected source: {recorded}")
        verify_recorded_code(root, source, expected_source)
        current_source = resolve_recorded_path(root, source)
        cached_code = marshal.loads(path.read_bytes()[16:])
        compiled_code = compile(current_source.read_bytes(), str(current_source), "exec")
        if cached_code != compiled_code:
            raise RuntimeError(f"Regenerated cache does not match audited source: {recorded}")
        return
    raise RuntimeError(f"Protected scientific file changed: {recorded}")
