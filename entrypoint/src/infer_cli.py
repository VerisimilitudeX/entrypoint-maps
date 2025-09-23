from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image

from satdist.fetch import fetch_satellite_bbox
from .model import EntranceRegressor
from .geo import pixel_xy_to_latlon_in_image
from .fetch_images_for_labels import compute_bbox


def load_model(weights_path: Path, device: torch.device) -> EntranceRegressor:
    model = EntranceRegressor(pretrained=False).to(device)
    ckpt = torch.load(weights_path, map_location=device)
    if "model" in ckpt:
        state_dict = ckpt["model"]
    else:
        state_dict = ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return model


def fetch_image(center_lat: float, center_lon: float, zoom: int, img_size: int, pad: float) -> tuple[Image.Image, dict[str, float]]:
    south, west, north, east = compute_bbox(center_lat, center_lon, zoom, img_size)
    if pad > 0:
        lat_pad = (north - south) * pad
        lon_pad = (east - west) * pad
        south -= lat_pad
        north += lat_pad
        west -= lon_pad
        east += lon_pad
    data = fetch_satellite_bbox(south, west, north, east, width=img_size, height=img_size)
    img = Image.open(io.BytesIO(data)).convert("RGB")
    bbox = {"south": south, "west": west, "north": north, "east": east}
    return img, bbox


def run_inference(center_lat: float, center_lon: float, zoom: int, img_size: int, pad: float, weights: Path, device: torch.device, save_path: Path | None = None) -> dict[str, object]:
    model = load_model(weights, device)
    img, bbox = fetch_image(center_lat, center_lon, zoom, img_size, pad)
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(save_path)

    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        preds = model(x)[0].cpu()
    x_norm = float(torch.clamp(preds[0], 0.0, 1.0))
    y_norm = float(torch.clamp(preds[1], 0.0, 1.0))
    px = x_norm * img_size
    py = y_norm * img_size
    lat, lon = pixel_xy_to_latlon_in_image(px, py, center_lat, center_lon, zoom, img_size)

    return {
        "center_lat": center_lat,
        "center_lon": center_lon,
        "zoom": zoom,
        "img_size": img_size,
        "pad": pad,
        "bbox": bbox,
        "prediction": {
            "x_norm": x_norm,
            "y_norm": y_norm,
            "pixel_x": px,
            "pixel_y": py,
            "lat": lat,
            "lon": lon,
        },
        "saved_image": str(save_path) if save_path else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch imagery and run EntranceRegressor inference")
    parser.add_argument("--center-lat", type=float, required=True)
    parser.add_argument("--center-lon", type=float, required=True)
    parser.add_argument("--zoom", type=int, default=19)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--pad", type=float, default=0.1)
    parser.add_argument("--weights", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--save-image", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.device == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        result = run_inference(
            center_lat=args.center_lat,
            center_lon=args.center_lon,
            zoom=args.zoom,
            img_size=args.img_size,
            pad=args.pad,
            weights=args.weights,
            device=device,
            save_path=args.save_image,
        )
    except Exception as exc:  # noqa: BLE001
        json.dump({"error": str(exc)}, sys.stdout)
        sys.stdout.write("\n")
        return 1

    json.dump(result, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
