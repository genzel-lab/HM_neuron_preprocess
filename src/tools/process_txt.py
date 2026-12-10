"""Read the trial summary text file written by the hexmaze tracker.

The file has a header ("Rat number: 1 , Date: 20201010") and then one
block per trial:

    Summary Trial 3
    Trial End (Sync Seconds): 1602334455.2
    <column header line>
    ('101', '102') (12.5, 14.0) 1.5 0.6 0.4
    ...

Each transition row is: (start node, next node) (start time, end time)
duration length velocity. Times are either plain seconds or HH:MM:SS.mmm.
"""
import argparse
import re
from pathlib import Path
import pandas as pd  # the result is returned as a DataFrame

# One whole trial block. The body runs until the next "Summary Trial" or
# the end of the file.
TRIAL_BLOCK_PATTERN = (
    r'Summary Trial (\d+)\r?\nTrial End \(Sync Seconds\): ([^\n]+)\r?\n'
    r'(.*?)(?=Summary Trial|\Z)'
)

# One transition row, e.g. ('101', '102') (12.5, 14.0) 1.5 0.6 0.4
TRANSITION_PATTERN = (
    r"\('(\d+)',\s*'(\d+)'\)\s+\(([^,]+),\s*([^)]+)\)"
    r"\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)"
)

HEADER_PATTERN = r'Rat number: (\d+)\s*,\s*Date: (\d+)'


def parse_time(t):  # str -> seconds (float)
    """Return seconds for a plain number or an HH:MM:SS(.mmm) string."""
    # Times inside the brackets may still carry quotes, remove them.
    cleaned = t.strip().strip("'").strip('"')

    if re.match(r'^\d+(\.\d+)?$', cleaned):
        return float(cleaned)

    if re.match(r'^\d+:\d+:\d+(\.\d+)?$', cleaned):
        hours, minutes, seconds = cleaned.split(':')
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    raise ValueError(f"Unknown time format: {cleaned}")
# ----------------------------------------------------------------------
def _rows_of_one_trial(trial_number, end_time, body):
    """Turn the body text of one trial into a list of transition dicts."""
    rows = []
    first_start_time = None

    # The first line of the body is the column header, so skip it.
    body_lines = body.strip().split('\n')[1:]
    for one_line in body_lines:
        one_line = one_line.strip()
        if not one_line or 'Start-Next' in one_line:
            continue

        found = re.match(TRANSITION_PATTERN, one_line)
        if found is None:
            continue

        start_time = parse_time(found.group(3))
        stop_time = parse_time(found.group(4))
        # The trial starts with its first transition.
        if first_start_time is None:
            first_start_time = start_time

        rows.append({
            'Trial_Num': trial_number,
            'Start_node': found.group(1),
            'Next_node': found.group(2),
            'Time_start': start_time,
            'Time_end': stop_time,
            'Diff_s': float(found.group(5)),
            'Length_m': float(found.group(6)),
            'Velocity_m_s': float(found.group(7)),
            'Trial_start_time': first_start_time,
            'Trial_end_time': end_time,
        })
    return rows
# ----------------------------------------------------------------------
def process_txt(filepath):  # path -> DataFrame of transitions
    """Read all transitions of all trials into one DataFrame.

    Parameter:
        filepath: the .txt file, or a folder; for a folder the first .txt
            file found in it is used.

    Result:
        pd.DataFrame with columns Trial_Num, Start_node, Next_node,
        Time_start, Time_end, Diff_s, Length_m, Velocity_m_s,
        Trial_start_time, Trial_end_time (empty if nothing was found)."""
    source = Path(filepath)
    if source.is_dir():
        candidates = list(source.glob('*.txt'))
        if not candidates:
            raise FileNotFoundError(f"No .txt files found in {source}")
        source = candidates[0]

    text = source.read_text()

    # The header (rat number and date) is read but not returned; it is
    # kept here as documentation of the file layout.
    header = re.search(HEADER_PATTERN, text)
    rat_number = int(header.group(1)) if header else None  # noqa: F841
    session_date = header.group(2) if header else None  # noqa: F841

    transitions = []
    for block in re.finditer(TRIAL_BLOCK_PATTERN, text, re.DOTALL):
        transitions.extend(_rows_of_one_trial(
            trial_number=int(block.group(1)),
            end_time=parse_time(block.group(2)),
            body=block.group(3),
        ))

    return pd.DataFrame(transitions)


def _demo():
    parser = argparse.ArgumentParser(description="Print the transitions of a trial summary file.")
    parser.add_argument("path", help="trial summary .txt file, or the session folder holding it")
    arguments = parser.parse_args()
    print(process_txt(arguments.path))
if __name__ == '__main__':
    _demo()
