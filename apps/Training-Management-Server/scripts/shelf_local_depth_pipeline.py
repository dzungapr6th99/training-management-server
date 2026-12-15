"""Generate shelf-local Franka demonstrations with aligned wrist RGB and depth."""

from shelf_local_pipeline import main

if __name__ == "__main__":
    raise SystemExit(main(record_depth=True))
