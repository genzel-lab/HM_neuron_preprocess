"""Find the data files that belong to one recording session.

A session folder holds tracker logs (.log), the trial summary (.txt),
tracker CSV files (.csv), sub folders with numpy arrays (.npy) and the
merged maze recording (.rec). Every file gets a short "key" so other code
can ask for e.g. ``csv_paths["coordinates_full"]`` without knowing the
date and rat number in the file name.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
import sys  # sys.exit stops the program with a readable message


# Text used to indent every line of the SessionPaths summary.
INDENT = "      "

def normalize_key(path: Path) -> str:  # file path -> short lookup key
    """Turn a file path into a short, lower-case lookup key.

    The "<date>_<RatN>_" prefix is dropped, so the same kind of file has the
    same key in every session. The extension is always dropped.

    Examples:
      20200914_Rat1_Coordinates_Full.csv  -> coordinates_full
      20200914_Rat1_framewise_ts.csv      -> framewise_ts
      stitched_framewise_seconds.csv      -> stitched_framewise_seconds
      20200914_Rat1_framewise_seconds.csv -> framewise_seconds"""
    name_without_extension = path.stem

    # Cut at most two times, so the remainder may itself contain "_".
    pieces = name_without_extension.split("_", 2)
    has_date_and_rat_prefix = (
        len(pieces) == 3
        and pieces[0].isdigit()
        and pieces[1].lower().startswith("rat")
    )
    if has_date_and_rat_prefix:
        return pieces[2].lower()

    # Any other naming scheme: keep the whole name as the key.
    return name_without_extension.lower()


def add_unique(key_to_path: dict[str, Path], path: Path) -> None:
    """Store ``path`` under its key, refusing to overwrite an existing key.

    Two different files can end up with the same key. Raising here makes
    that visible instead of silently losing one of the files."""
    new_key = normalize_key(path)
    if new_key in key_to_path:
        already_there = key_to_path[new_key].name
        raise ValueError(
            f"Duplicate normalized key '{new_key}': {already_there} and {path.name}"
        )
    key_to_path[new_key] = path


@dataclass()
class SessionPaths(object):
    """All files found in one session folder, grouped by file type."""

    log_paths: Dict[str, Path] = field(default_factory=dict)
    txt_paths: Dict[str, Path] = field(default_factory=dict)
    csv_paths: Dict[str, Path] = field(default_factory=dict)
    numpy_paths: Dict[str, Path] = field(default_factory=dict)
    # For folders the key is not useful, so a plain list is enough.
    folder_paths: List[Path] = field(default_factory=list)
    maze_merged_rec: Optional[Path] = field(default=None)
    # How the object looks when it is printed.
    def __str__(self) -> str:
        """Readable overview of the files, used when printing a session."""
        blocks = [
            _describe_files(INDENT + "LOG files", self.log_paths),
            _describe_files(INDENT + "TXT files", self.txt_paths),
            _describe_files(INDENT + "CSV files", self.csv_paths),
            _describe_folders(self.folder_paths, self.numpy_paths),
        ]

        if self.maze_merged_rec:
            rec_name = self.maze_merged_rec.name
        else:
            rec_name = "None"
        blocks.append(f"{INDENT}Maze REC: {rec_name}")

        blocks.append(" --------------------------------- ")
        return "\n\n".join(blocks)


def _describe_files(title: str, key_to_path: dict[str, Path]) -> str:
    """One title line, then one line per file name."""
    if not key_to_path:
        return f"{title}: None"

    text_lines = [f"{title}:"]
    for file_path in key_to_path.values():
        text_lines.append(f"{INDENT}- {file_path.name}")
    return "\n".join(text_lines)


def _describe_folders(folders: list[Path], numpy_files: dict[str, Path]) -> str:
    """List every sub folder with the .npy files that live inside it."""
    if not folders:
        return INDENT + "Folders: None"

    text_lines = [INDENT + "Folders:"]
    for one_folder in folders:
        text_lines.append(f"{INDENT}{one_folder.name}/")

        # The numpy dict holds files from all folders; keep only this one's.
        inside = [npy for npy in numpy_files.values() if npy.parent == one_folder]
        if not inside:
            text_lines.append(INDENT + "(no .npy files)")
        for npy in inside:
            text_lines.append(f"{INDENT}- {npy.name}")

    return "\n".join(text_lines)

# skips dot-files: hidden files and macOS AppleDouble sidecars (._*), which
# appear alongside real data on network/exFAT shares. Real data files never
# start with a dot, so these are always junk and must not be globbed in.
def _is_hidden(p: Path) -> bool:
    return p.name.startswith(".")


def _collect(folder: Path, pattern: str, key_to_path: dict[str, Path]) -> None:
    """Add every visible file in ``folder`` that matches ``pattern``.

    Files are sorted by name first, so the order is the same on every
    operating system.
    """
    for found in sorted(folder.glob(pattern)):
        if not _is_hidden(found):
            add_unique(key_to_path, found)


def find_paths(work_dir: Path) -> SessionPaths:  # session folder -> its files
    """Scan one session folder and return all files it contains."""
    # Stop early with a clear message instead of a confusing glob error.
    folder_is_missing = not work_dir.exists()
    if folder_is_missing:
        problem = f"Error: work directory does not exist: {work_dir}"
        sys.exit(problem)
    # Collect each file type into its own dictionary.
    logs: dict[str, Path] = {}
    _collect(work_dir, "*.log", logs)

    texts: dict[str, Path] = {}
    _collect(work_dir, "*.txt", texts)

    tables: dict[str, Path] = {}
    _collect(work_dir, "*.csv", tables)

    sub_folders = sorted(
        entry for entry in work_dir.iterdir()
        if entry.is_dir() and not _is_hidden(entry)
    )

    # The .npy files are one level deeper, inside the sub folders.
    arrays: dict[str, Path] = {}
    for sub_folder in sub_folders:
        _collect(sub_folder, "*.npy", arrays)

    # Only the first .rec whose name says "maze_merged" is used.
    merged_rec = next(
        (
            candidate for candidate in work_dir.glob("*.rec")
            if not _is_hidden(candidate) and "maze_merged" in candidate.name.lower()
        ),
        None,
    )

    session = SessionPaths(log_paths=logs, txt_paths=texts, csv_paths=tables,
                           numpy_paths=arrays, folder_paths=sub_folders,
                           maze_merged_rec=merged_rec)
    return session
# ------------------------------------------------ session folder names
def parse_folder_name(folder_name: str) -> tuple[str, str]:  # (identifier, note)
    """Split a folder name into (session identifier, note).

    The identifier runs up to and including the first group of 8 digits
    in a row (normally the date). Whatever follows is the note, kept
    exactly so that ``identifier + note`` gives back the folder name.
    Without 8 digits in a row the whole name is the identifier.

    For example:
      "20210612_Rat5"        gives ("20210612", "_Rat5")
      "session_1"            gives ("session_1", "")
      "20210612_missing_lfp" gives ("20210612", "_missing_lfp")
      "some_folder"          gives ("some_folder", "")"""
    date_length = 8
    last_possible_start = len(folder_name) - date_length

    for start in range(last_possible_start + 1):
        window = folder_name[start:start + date_length]
        if all(character.isdigit() for character in window):
            cut = start + date_length
            return folder_name[:cut], folder_name[cut:]

    # No date found: the whole name is the identifier and there is no note.
    return (folder_name, "")
# ------------------------------------------------ list all sessions
def find_session_folders(sessions_dir: Path) -> tuple[List[Path], List[str]]:
    """List the session folders inside ``sessions_dir``.

    Returns two lists of equal length: the session paths (named only by
    the session identifier, see parse_folder_name) and the note that was
    cut off each folder name."""
    folder_is_missing = not sessions_dir.exists()
    if folder_is_missing:
        problem = f"Error: sessions directory does not exist: {sessions_dir}"
        sys.exit(problem)
    # Sorting keeps the session order the same on every computer.
    all_sub_folders = sorted(entry for entry in sessions_dir.iterdir() if entry.is_dir())
    session_paths: list[Path] = []
    session_notes: list[str] = []
    for sub_folder in all_sub_folders:
        identifier, note = parse_folder_name(sub_folder.name)
        session_paths.append(sub_folder.parent / identifier)
        session_notes.append(note)
    return session_paths, session_notes
