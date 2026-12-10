"""Combine the tracker coordinates with frame times and cut them into trials.

The coordinates CSV has one row per video frame with the rat position and
the trial number. The framewise CSV gives a time for each frame. Together
they become one table with one row per trial, where every cell holds a
numpy array with that trial's values.
"""
import argparse
from pathlib import Path  # turns the command-line text into a path
import numpy as np
import pandas as pd  # all inputs and outputs are DataFrames
# Bare imports: this folder (src/tools) is put on sys.path by the callers.
from pathnames import find_session_folders, find_paths
from process_log import process_log  # noqa: F401  (kept importable from here)
# ----------------------------------------------------------------------
# Column with index 'col_index' (default = 1) of dataframe 'df_2' is inserted in dataframe 'df_1'.
# Positional (by row index): only correct when df_1 has exactly one row per frame,
# starting at frame 0. Use merge_on_frame for coordinates + framewise timestamps.
def merge_df(df_1, df_2, col_label=None, col_index=1, insert_index=1):
    combined = df_1.copy()
    new_column = df_2.iloc[:, col_index]
    combined.insert(insert_index, col_label, new_column)
    return combined
# ----------------------------------------------------------------------
FRAME_COLUMNS = ("Frame_Index", "Frame Number", "Frame_Number", "frame")


def _frame_column(df):
    return next((c for c in FRAME_COLUMNS if c in df.columns), None)


# Insert the timestamp column of a framewise CSV (Frame Number, <time>) into the
# coordinates, matched on the frame index. Rows of a tracker file whose frames were
# skipped, repeated or started late still get their own frame's timestamp; a frame
# without a timestamp gets NaN (and is reported) instead of a neighbour's time.
def merge_on_frame(df_coords, df_framewise, col_label='Time (seconds)', col_index=1,
                   insert_index=1):
    fc, ff = _frame_column(df_coords), _frame_column(df_framewise)
    if fc is None or ff is None:
        print(f"[merge_on_frame] no frame column ({fc}, {ff}); falling back to row order")
        return merge_df(df_coords, df_framewise, col_label, col_index, insert_index)
    times = pd.Series(df_framewise.iloc[:, col_index].to_numpy(),
                      index=pd.to_numeric(df_framewise[ff], errors="coerce").astype("Int64"))
    times = times[~times.index.duplicated(keep="first")]
    frames = pd.to_numeric(df_coords[fc], errors="coerce").astype("Int64")
    values = times.reindex(frames).to_numpy()
    missing = int(pd.isna(values).sum())
    if missing:
        print(f"[merge_on_frame] {missing} of {len(values)} rows have no framewise timestamp")
    out = df_coords.copy()
    out.insert(insert_index, col_label, values)
    return out


def filter_nan_in_col(df, label):  # e.g. label="Trial_Num"
    """Drop the rows where column ``label`` is empty (e.g. frames outside a trial)."""
    keep = df[label].notna()
    return df[keep]

# ----------------------------------------------------------------------
def nest_df(df):  # many rows -> one row of lists
    """Squash a table into a single row: each cell holds a whole column as a list."""
    one_row = {}
    for column in df.columns:
        one_row[column] = [df[column].tolist()]
    return pd.DataFrame(one_row)

# ----------------------------------------------------------------------
def split_trials(df, trial_col='Trial_Num'):  # one row per trial
    """Make one row per trial; each cell is a numpy array of that trial's frames.

    The trial numbers become the (integer) index and ``trial_col`` itself is
    not kept as a column.
    """
    by_trial = df.groupby(trial_col)

    per_column = {}
    for column in df.columns:
        if column == trial_col:
            continue
        # Use np.array (not list) so later code can do maths on each cell.
        per_column[column] = by_trial[column].apply(lambda values: np.array(values))

    result = pd.DataFrame(per_column)
    result.set_index(result.index.astype(int), inplace=True)
    return result

# ----------------------------------------------------------------------
def extract_col_by_name(df, session_nr, trial_nr, col_name):  # one cell
    """Value of ``col_name`` for one (session, trial) row of a multi-index table."""
    row = df.loc[(session_nr, trial_nr)]
    return row[col_name]

# ----------------------------------------------------------------------
def process_df(df_coordinates, df_framewise_seconds):  # -> one row per trial
    """Coordinates + frame times -> one row per trial (see split_trials)."""
    with_times = merge_on_frame(df_coordinates, df_framewise_seconds, 'Time (seconds)', 1)

    # Frames without a trial number are outside any trial.
    only_trials = filter_nan_in_col(with_times, 'Trial_Num')

    return split_trials(only_trials, 'Trial_Num')


def _demo():
    """Run process_df on the first session found in a folder of sessions."""
    parser = argparse.ArgumentParser(description="Split the first session's tracking data into trials.")
    parser.add_argument("sessions_dir", help="folder that holds the session folders")
    arguments = parser.parse_args()
    session_dirs, _ = find_session_folders(Path(arguments.sessions_dir))
    if not session_dirs:
        print("No session folders found.")
        return
    session = find_paths(session_dirs[0])
    print(f"Session {session_dirs[0].name}:")
    print(session, '\n')
    coordinates = pd.read_csv(session.csv_paths['coordinates_full'])
    frame_times = pd.read_csv(session.csv_paths['framewise_seconds'])
    trials = process_df(coordinates, frame_times)
    print(trials)
# ----------------------------------------------------------------------
if __name__ == '__main__':
    _demo()
