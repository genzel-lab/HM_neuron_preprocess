"""Read the hexmaze tracker log into a table of rat positions.

A log line looks roughly like
    INFO: 0:01:02.345 1600000000.5: The rat position is: (120, 340) @ 1867
Every part before the message is optional. Lines that say
"Recording Trial N" mark where trial N starts.
"""
from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import re, sys  # regular expressions for the log lines; sys.exit on failure
# ----------------------------------------------------------------------
# Splits a log line into: level, video time, system time and the message.
# The ":" after the system time is matched on its own so it does not end up
# at the start of the message.
LOG_LINE_PATTERN = re.compile(
    r'^(?:(?P<level>[A-Z]+)\s*:\s*)?'
    r'(?:(?P<video>\d{1,2}:\d{1,2}:\d{1,2}\.\d{3})\s*)?'
    r'(?:(?P<sys>\d+(?:\.\d+)?)\s*)?'
    r'(?::\s*)?'
    r'(?P<msg>.*)$'
)

# Finds "(x, y) @ frame" in a message. Numbers may be written as floats and
# spaces inside the brackets are allowed.
POSITION_PATTERN = re.compile(
    r'The rat position is:\s*\(\s*(?P<x>-?[\d\.]+),\s*(?P<y>-?[\d\.]+)\s*\)'
    r'\s*@\s*(?P<frame>[\d\.]+)'
)

# ----------------------------------------------------------------------
def parse_video_to_seconds(ts_str):  # "H:MM:SS.mmm" -> seconds
    """Convert a video time string to seconds; None if it can't be read."""
    seconds = None
    if ts_str:
        # Any piece that is not a number makes the whole time unknown (None).
        try:
            hours, minutes, rest = ts_str.split(":")
            whole_seconds, millis = rest.split(".")
            duration = timedelta(hours=int(hours), minutes=int(minutes),
                                 seconds=int(whole_seconds), milliseconds=int(millis))
            seconds = duration.total_seconds()
        except Exception:
            seconds = None
    return seconds


def filter_nan_in_col(df, label):  # drop rows without a value in `label`
    """Keep only the rows where column ``label`` has a value."""
    has_value = df[label].notna()
    return df[has_value]


def _event_name(message):
    """Name the kind of a non-position message."""
    if message.startswith("Video Imported"):
        return "video_imported"
    if message.startswith("Recording Trial"):
        return "recording_start"
    return "message"


def _read_one_log(log_file):
    """Return one dict per useful line of a single log file."""
    rows = []
    with Path(log_file).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            text = raw_line.strip()
            if not text:
                continue

            parts = LOG_LINE_PATTERN.match(text)
            if parts is None:
                continue
            message = parts.group("msg")
            system_time = parts.group("sys")

            x_pixel = None
            y_pixel = None
            position = POSITION_PATTERN.search(message)
            if position is None:
                event = _event_name(message)
            else:
                # Go through float() first, so "100.0" is accepted as well.
                try:
                    x_pixel = int(float(position.group("x")))
                    y_pixel = int(float(position.group("y")))
                    int(float(position.group("frame")))  # only checks it is a number
                except ValueError:
                    print(f"Skipping malformed number in: {text}")
                    continue
                event = "rat_position"

            rows.append({
                "video_seconds": parse_video_to_seconds(parts.group("video")),
                "sys_time": float(system_time) if system_time else None,
                "event": event,
                "x": x_pixel,
                "y": y_pixel,
                "raw": message,
            })
    return rows


def _label_trials(df_log):
    """Add a 'Trial_Number' first column.

    Each "Recording Trial N" row and every row after it (up to the next
    such row) gets number N. Rows before the first trial stay None.
    """
    start_rows = np.where(df_log['event'].values == 'recording_start')[0]
    df_log.insert(0, 'Trial_Number', None)
    total_rows = len(df_log)
    for position, first_row in enumerate(start_rows):
        # The trial number is the last word of the message.
        number = int(df_log['raw'][first_row].split()[-1])
        is_last_trial = position == len(start_rows) - 1
        stop_row = total_rows if is_last_trial else start_rows[position + 1]
        # .loc with labels includes the end, hence "- 1".
        df_log.loc[first_row:stop_row - 1, "Trial_Number"] = number
    return df_log


def process_log(paths):
    """Parse all tracker logs in ``paths.log_paths``.

    Returns (df_log, trial_starts): the position rows with their trial
    number, and the row positions where a new trial begins.
    Exits the program when no row could be read from any log.
    """
    tables = []
    for log_file in paths.log_paths:
        print(f"Parsing: {log_file}")
        rows = _read_one_log(log_file)
        if rows:
            tables.append(pd.DataFrame(rows))
            print(f" -> Extracted {len(rows)} rows.")

    if not tables:
        sys.exit("No valid data parsed from logs.")
    df_log = pd.concat(tables, ignore_index=True)
    df_log = _label_trials(df_log)
    # Keep only position rows that have a system time.
    df_log = filter_nan_in_col(df_log, "x")
    df_log = filter_nan_in_col(df_log, "sys_time")
    # Rows were removed, so find the trial borders again on what is left.
    trial_numbers = df_log['Trial_Number'].values
    trial_starts = np.where(np.diff(trial_numbers) != 0)[0] + 1
    return (df_log, trial_starts)
