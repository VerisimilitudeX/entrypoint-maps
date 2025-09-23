from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from satdist.fetch import save_satellite_bbox
from .geo import pixel_xy_to_latlon_in_image


def compute_bbox(center_lat: float, center_lon: float, zoom: int, size: int) -> tuple[float, float, float, float]:
    lats = []
    lons = []
    for px, py in ((0, 0), (size, 0), (0, size), (size, size)):
        lat, lon = pixel_xy_to_latlon_in_image(px, py, center_lat, center_lon, zoom, size)
        lats.append(lat)
        lons.append(lon)
    south = min(lats)
    north = max(lats)
    west = min(lons)
    east = max(lons)
    return south, west, north, east


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=Path("data/labels.csv"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--pad", type=float, default=0.0, help="Optional fractional padding around bbox")
    args = parser.parse_args()

    df = pd.read_csv(args.labels)
    for row in df.itertuples(index=False):
        image_path = Path(row.image_path)
        if image_path.exists() and not args.overwrite:
            print(f"skip {image_path} (exists)")
            continue
        image_path.parent.mkdir(parents=True, exist_ok=True)
        south, west, north, east = compute_bbox(row.center_lat, row.center_lon, int(row.zoom), int(row.img_size_px))
        if args.pad > 0:
            lat_pad = (north - south) * args.pad
            lon_pad = (east - west) * args.pad
            south -= lat_pad
            north += lat_pad
            west -= lon_pad
            east += lon_pad
        print(f"fetch {image_path} -> ({south:.6f},{west:.6f},{north:.6f},{east:.6f})")
        save_satellite_bbox(south, west, north, east, width=int(row.img_size_px), height=int(row.img_size_px), out=str(image_path))


if __name__ == "__main__":
    main()
