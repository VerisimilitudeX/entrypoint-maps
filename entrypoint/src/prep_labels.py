import argparse
import pandas as pd
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError
from time import sleep

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_csv", type=str, default="data/Training Data - Sheet1.csv")
    p.add_argument("--out_csv", type=str, default="data/labels.csv")
    p.add_argument("--zoom", type=int, default=19)
    p.add_argument("--img_size_px", type=int, default=512)
    p.add_argument("--image_root", type=str, default="data/images")
    p.add_argument("--delay_s", type=float, default=1.2)  # be polite to Nominatim
    args = p.parse_args()

    df = pd.read_csv(args.in_csv)
    # Expect columns: Building, Address, Entrance (lat, long)
    def parse_pair(s):
        if not isinstance(s, str):
            return None
        parts = [p.strip() for p in str(s).split(",")]
        if len(parts) != 2 or not parts[0] or not parts[1]:
            return None
        return float(parts[0]), float(parts[1])

    geocoder = Nominatim(user_agent="entrypoint_poc")
    rows = []
    for i, r in df.iterrows():
        parsed = parse_pair(r["Entrance (lat, long)"])
        if parsed is None:
            print(f"Warning: missing entrance lat/lon for '{r['Building']}', skipping")
            continue
        ent_lat, ent_lon = parsed
        # Geocode center from address as a proxy for building centroid
        loc = None
        for attempt in range(3):
            try:
                loc = geocoder.geocode(r["Address"], timeout=20)
            except (GeocoderTimedOut, GeocoderServiceError) as exc:
                print(f"Warning: geocode attempt {attempt + 1} failed for '{r['Address']}': {exc}")
                sleep(args.delay_s)
                continue
            if loc is not None:
                break
        if loc is None:
            print(f"Warning: could not geocode '{r['Address']}', skipping")
            continue
        center_lat, center_lon = loc.latitude, loc.longitude
        img_path = f"{args.image_root}/{r['Building'].replace(' ','_')}.png"
        rows.append({
            "image_path": img_path,
            "center_lat": center_lat,
            "center_lon": center_lon,
            "entrance_lat": ent_lat,
            "entrance_lon": ent_lon,
            "zoom": args.zoom,
            "img_size_px": args.img_size_px
        })
        sleep(args.delay_s)

    out = pd.DataFrame(rows)
    out.to_csv(args.out_csv, index=False)
    print(f"Wrote {len(out)} rows to {args.out_csv}")

if __name__ == "__main__":
    main()
