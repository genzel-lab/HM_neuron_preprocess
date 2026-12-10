"""Step d, part 2: run DeepLabCut on the cropped eye video and write the
predicted keypoints back into the session's *_with_frames.csv.

Order of work:
  1. find the cropped video and the CSV in the op folder
  2. DeepLabCut predicts x / y of every bodypart on every video frame
  3. put the predictions on the CSV rows that went into the video
  4. turn crop pixels back into eye-camera pixels
  5. make mid_brain the origin
  6. save the CSV over itself, then draw a labelled video for checking
"""
import argparse  # reads the command-line options
from pathlib import Path  # file paths that work on Windows and macOS alike
from typing import Optional  # "Optional[Path]" = a Path or None
import numpy as np  # NaN and plain arrays
import pandas as pd  # the CSV and DeepLabCut's .h5 output are tables
# ----------------------------------------------------------------------------

# Folders that hold copies of the session's files, never the files to work on:
# clock_qc.py / rewrite_nwb_lfp.py keep the originals they replaced in these.
_BACKUP_DIRS = {"clock_repair_backup", "lfp_fix_backup", "clock_qc"}


def _find_files(folder: Path, pattern: str) -> list:
    """Files matching `pattern` below `folder`, the ones nearest the top first.

    Leaves out macOS "._" sidecars (a Mac writes one next to every file on the
    share; they match the pattern, sort first and are not CSVs / videos) and
    everything inside a backup folder — a bare rglob()[0] could return either."""
    hits = [p for p in folder.rglob(pattern)
            if not p.name.startswith("._")
            and not _BACKUP_DIRS.intersection(p.relative_to(folder).parts[:-1])]
    return sorted(hits, key=lambda p: (len(p.relative_to(folder).parts), str(p).lower()))


def _first_or_none(paths: list) -> Optional[Path]:
    """The first path of the list, or None when the list is empty."""
    if len(paths) == 0:
        return None
    return paths[0]


def _load_deeplabcut():
    """Import DeepLabCut only when it is really needed.

    DeepLabCut is a big GPU install. Importing it here (and not at the top of
    the file) lets the rest of this module be imported and tested without it.
    If it is missing, the user gets a clear message instead of a bare
    ModuleNotFoundError."""
    try:
        import deeplabcut
    except ImportError as error:
        raise ImportError(
            "DeepLabCut is not installed in this Python environment "
            "(pip install deeplabcut). It is needed for step d inference."
        ) from error
    return deeplabcut


# The two videos step d part 1 (tracking_eyes.py) writes. Both hold the same
# frames at the same size, so DeepLabCut can read either one:
#   "crop" = the box around the rat enlarged the plain way (real camera pixels)
#   "sr"   = the same box enlarged by the super-resolution network, which looks
#            sharper but draws detail the camera did not record
VIDEO_NAMES = {"crop": "collected_frames_crop.mp4",
               "sr": "collected_frames_crop_sr.mp4"}


def find_collected_video(op_path: Path, which: str = "crop") -> Optional[Path]:
    """The cropped video DeepLabCut should read ('crop' or 'sr'), or None."""
    video_name = VIDEO_NAMES[which]
    return _first_or_none(_find_files(op_path, video_name))
# ----------------------------------------------------------------------------

def find_with_frames_csv(
        op_path: Path) -> Optional[Path]:
    """The tracking CSV (*_with_frames.csv) of the session, or None."""
    return _first_or_none(_find_files(op_path, "*_with_frames.csv"))
# ----------------------------------------------------------------------------

def run_dlc(config_path: Path, video_path: Path, shuffle: int = 2) -> pd.DataFrame:
    """Let DeepLabCut predict the keypoints on the video.

    Returns one row per video frame. The columns are (bodypart, coords) pairs,
    and only the x and y coordinates are kept (the likelihood is dropped)."""
    deeplabcut = _load_deeplabcut()
    deeplabcut.analyze_videos(str(config_path), [str(video_path)],
                              shuffle=shuffle, save_as_csv=True)

    # DeepLabCut saves its result next to the video, named
    # <video stem>DLC_<network>...shuffle<N>_<iteration>.h5
    pattern = f"{video_path.stem}DLC*shuffle{shuffle}*.h5"
    result_files = sorted(video_path.parent.glob(pattern))
    if len(result_files) == 0:
        message = f"No DLC output found for {video_path}"
        raise FileNotFoundError(message)
    predictions = pd.read_hdf(result_files[0])

    # The columns have three levels: scorer / bodyparts / coords.
    # The scorer (network name) is the same everywhere, so drop that level.
    predictions.columns = predictions.columns.droplevel(0)
    coord_of_each_column = predictions.columns.get_level_values("coords")
    is_x_or_y = coord_of_each_column.isin(["x", "y"])
    return predictions.loc[:, is_x_or_y]
# ----------------------------------------------------------------------------

def center_on_mid_brain(df: pd.DataFrame, dlc_df: pd.DataFrame, written_rows: np.ndarray) -> pd.DataFrame:
    # subtract mid_brain x,y from every bodypart so mid_brain is the origin
    if 'mid_brain_x' not in df.columns or 'mid_brain_y' not in df.columns:
        raise ValueError("mid_brain_x / mid_brain_y not found. Check the bodypart name in the DLC config.")

    bodyparts = dlc_df.columns.get_level_values(0).unique()
    ref_x = df.loc[written_rows, 'mid_brain_x']
    ref_y = df.loc[written_rows, 'mid_brain_y']

    for bp in bodyparts:
        df.loc[written_rows, f"{bp}_x"] = df.loc[written_rows, f"{bp}_x"] - ref_x
        df.loc[written_rows, f"{bp}_y"] = df.loc[written_rows, f"{bp}_y"] - ref_y

    return df


def crop_pixels_to_eye_pixels(df: pd.DataFrame, dlc_df: pd.DataFrame, written_rows: np.ndarray) -> pd.DataFrame:
    """DeepLabCut saw the enlarged box around the rat, so its x / y are pixels of
    that box. Put them back into the eye camera's frame, the unit these columns
    always had:   eye = crop / crop_scale + crop corner."""
    scale = df.loc[written_rows, 'crop_scale'].astype(float)
    corner_x = df.loc[written_rows, 'crop_x0'].astype(float)
    corner_y = df.loc[written_rows, 'crop_y0'].astype(float)
    for bp in dlc_df.columns.get_level_values(0).unique():
        df.loc[written_rows, f"{bp}_x"] = df.loc[written_rows, f"{bp}_x"] / scale + corner_x
        df.loc[written_rows, f"{bp}_y"] = df.loc[written_rows, f"{bp}_y"] / scale + corner_y
    return df


def merge_coordinates(df: pd.DataFrame,
                      dlc_df: pd.DataFrame) -> pd.DataFrame:
    """Copy DeepLabCut's predictions onto the CSV rows that are in the video.

    Only rows with an extracted_frame_idx were written to the video, and they
    were written in CSV order, so video frame k belongs to the k-th such row.
    All other rows get NaN."""
    row_is_in_video = df['extracted_frame_idx'].notna()
    video_rows = df.index[row_is_in_video].to_numpy()

    # The two counts should match. If not (e.g. the video was cut short),
    # warn and pair them up only as far as both go.
    n_video_rows = len(video_rows)
    n_predictions = len(dlc_df)
    if n_video_rows != n_predictions:
        print(f"Warning: {n_video_rows} written rows vs {n_predictions} DLC frames. "
              f"Merging up to the shorter length.")
    n_pairs = min(n_video_rows, n_predictions)
    paired_rows = video_rows[:n_pairs]

    # One float column per (bodypart, coord), named like "nose_x"; NaN first.
    new_columns = []
    for bodypart, coord in dlc_df.columns:
        new_columns.append(f"{bodypart}_{coord}")
    for name in new_columns:
        df[name] = np.nan
        df[name] = df[name].astype(float)

    df.loc[paired_rows, new_columns] = dlc_df.to_numpy()[:n_pairs]

    # Crop pixels -> eye-camera pixels first, then make mid_brain the origin.
    in_eye_pixels = crop_pixels_to_eye_pixels(df, dlc_df, paired_rows)
    return center_on_mid_brain(in_eye_pixels, dlc_df, paired_rows)
# ----------------------------------------------------------------------------

def make_labeled_video(config_path: Path, video_path: Path, shuffle: int = 2):
    """Draw the predicted keypoints on the video, to check them by eye."""
    deeplabcut = _load_deeplabcut()
    deeplabcut.create_labeled_video(
        str(config_path),
        [str(video_path)],
        shuffle=shuffle,
    )
    print(f"Labeled video written next to: {video_path}")


def process_dlc_tracking(op_dir: str, config: str, csv_path: Optional[str] = None, shuffle: int = 2,
                         which_video: str = "crop"):
    """Whole step d part 2 for one op folder (see the order at the top)."""
    op_folder = Path(op_dir)
    dlc_config = Path(config)

    video = find_collected_video(op_folder, which_video)
    if video is None:
        raise FileNotFoundError(f"No {VIDEO_NAMES[which_video]} found in {op_folder}.")

    # An explicit --csv wins; otherwise look for the CSV in the op folder.
    csv_file = Path(csv_path) if csv_path else find_with_frames_csv(op_folder)
    if csv_file is None:
        raise FileNotFoundError(f"No *_with_frames.csv found in {op_folder}.")

    print(f"--- DLC Tracking ---\nConfig: {dlc_config}\nVideo: {video}\nCSV: {csv_file}\nShuffle: {shuffle}\n")

    # Check the CSV before the slow DeepLabCut run, so a bad CSV fails fast.
    table = pd.read_csv(csv_file)
    if 'extracted_frame_idx' not in table.columns:
        raise ValueError("CSV is missing 'extracted_frame_idx'. "
                         "Run the tracking pipeline first.")
    if not {'crop_x0', 'crop_y0', 'crop_scale'}.issubset(table.columns):
        raise ValueError("CSV is missing crop_x0 / crop_y0 / crop_scale. Run step d part 1 "
                         "(tracking_eyes.py) again so it writes the cropped video.")
    # The CSV is fine: now the slow part, DeepLabCut on the GPU.
    predictions = run_dlc(dlc_config, video, shuffle)
    table = merge_coordinates(table, predictions)

    # Save over the same CSV, so later steps find the keypoints in it.
    table.to_csv(csv_file, index=False)
    print(f"\nDone. Coordinates written back to: {csv_file}")

    make_labeled_video(dlc_config, video, shuffle)


def _build_argument_parser() -> argparse.ArgumentParser:
    """Command-line options. The runner passes --output_folder."""
    parser = argparse.ArgumentParser(
        description="Run DLC on collected frames and merge coordinates back into the CSV.")
    parser.add_argument(
        "-o", "--output_folder", "--op_folder", dest="op_folder", required=True,
        help="Op folder to read from and write to (the runner uses --output_folder)")
    parser.add_argument(
        "-g", "--config", required=True,
        help="config.yaml of the trained DeepLabCut project")
    parser.add_argument(
        "-c", "--csv",
        help="Use this *_with_frames.csv instead of searching the op folder (optional)")
    parser.add_argument("--shuffle", "-s", type=int, default=2, help="DLC shuffle index")
    parser.add_argument("--video", choices=sorted(VIDEO_NAMES), default="crop",
                        help="Which cropped video DeepLabCut reads: 'crop' = plain enlargement "
                             "(real pixels, default), 'sr' = super-resolved")
    return parser


def main():
    """Entry point. Returns the exit code: 0 = done, 1 = failed.

    Any failure prints one readable line instead of a long traceback, and the
    exit code 1 tells the runner that this step did not work."""
    args = _build_argument_parser().parse_args()
    try:  # catch everything, see the docstring
        process_dlc_tracking(args.op_folder, args.config, args.csv, args.shuffle, args.video)
    except Exception as error:
        print(f"Error: {error}")
        return 1
    return 0
# ----------------------------------------------------------------------------

if __name__ == '__main__':
    raise SystemExit(main())
