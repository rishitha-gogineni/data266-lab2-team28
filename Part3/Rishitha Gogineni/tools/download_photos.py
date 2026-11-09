"""Fetches the Commons originals that the photograph test inputs are cropped from.

Each entry's licence was read from the Commons API rather than assumed from the fact
that the file is hosted there; Commons carries many licences, most of which require
attribution and some of which forbid modification. Only public domain and CC0 files
were kept, because the test inputs are cropped, resized and in one case deliberately
degraded, and a no-derivatives licence would not allow that.

    python tools/download_photos.py

Originals land in data/images/_originals, which .gitignore excludes: they are large,
and anyone can re-fetch them from the URLs below.
"""
from __future__ import annotations

import pathlib
import urllib.request

OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "images" / "_originals"
UA = "DATA266-Lab2-coursework/1.0"

BASE = "https://upload.wikimedia.org/wikipedia/commons/"

FILES = {
    "portrait.jpg": BASE + "d/d3/Charles_May_portrait%2C_head_and_shoulders_view_-_DPLA_-_459c41071cec7aa25b492b9fef8330a7_%28page_1%29.jpg",
    "city.jpg": BASE + "d/da/2023_Amsterdam_poto_-_Woman_are_walking_the_pedestrian_crossing_over_the_city_road_Stadhouderskade_in_early_Spring_sunlight%3B_free_download_photo_in_high_resolutions_by_Fons_Heijnbroek_%2C_street_photography_in_The_Netherlands%2C_CCO.jpg",
    "stilllife.jpg": BASE + "c/cc/Jan_Davidsz_de_Heem_-_Still_Life_with_Fruit_in_a_Wan-Li_Bowl.jpg",
    "landscape.jpg": BASE + "2/27/Chepino_Valley_Landscape.jpg",
    "two.jpg": BASE + "a/a2/20171027-AMS-LSC-0205_%2838037158392%29.jpg",
    "publicfigure.jpg": BASE + "8/8e/Al_Gore%2C_Vice_President_of_the_United_States%2C_official_portrait_1994_%283x4_cropped%29.jpg",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        target = OUT / name
        if target.exists():
            print(f"  {name} already present")
            continue
        request = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(request, timeout=120) as response:
            target.write_bytes(response.read())
        print(f"  {name}  {target.stat().st_size // 1024} KiB")


if __name__ == "__main__":
    main()
