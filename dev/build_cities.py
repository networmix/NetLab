"""Build the list of cities and airports in which the browser finds a place.

Reads files of GeoNames (https://download.geonames.org/export/dump/, CC BY 4.0) and
OurAirports (https://ourairports.com/data/, public domain) and writes
``netlab_ui/static/next/map/cities.json``:

    python dev/build_cities.py GEONAMES_FOLDER airports.csv

The folder has ``cities15000.txt``, ``admin1CodesASCII.txt`` and
``countryInfo.txt``. ``ui/cities/LICENSE.txt`` says what is kept of them.
"""

import csv
import json
import math
import sys
import unicodedata
from pathlib import Path

OUTPUT = Path(__file__).parents[1] / "netlab_ui/static/next/map/cities.json"
# A part of a city, or a place that is abandoned, historical or destroyed.
LEFT_OUT = {"PPLX", "PPLH", "PPLQ", "PPLW"}
City = tuple[str, str, float, float, int]


def read_rows(path: Path) -> list[list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.split("\t") for line in lines if line and line[0] != "#"]


def plain(text: str) -> str:
    """Write a name in ASCII letters."""
    letters = unicodedata.normalize("NFKD", text).encode("ascii", "ignore")
    return letters.decode()


def read_cities(folder: Path, countries: dict[str, str]) -> list[City]:
    """Read cities from the largest to the smallest, one of each name in a region."""
    regions = {row[0]: row[1] for row in read_rows(folder / "admin1CodesASCII.txt")}
    cities: dict[tuple[str, str], City] = {}
    rows = read_rows(folder / "cities15000.txt")
    for row in sorted(rows, key=lambda row: -int(row[14])):
        country, region = row[8], row[10]
        if row[7] in LEFT_OUT:
            continue
        state = regions.get(f"{country}.{region}", "")
        if country in ("US", "CA") and region.isalpha():
            state = region
        parts = (plain(state), countries.get(country, country))
        area = ", ".join(dict.fromkeys(part for part in parts if part))
        if country == "US":
            area = f"{state}, US"
        name = row[2] or plain(row[1])
        place = round(float(row[4]), 2), round(float(row[5]), 2)
        if name:
            size = round(int(row[14]) / 1000)
            cities.setdefault((name, area), (name, area, *place, size))
    return list(cities.values())


def served(cities: list[City], latitude: float, longitude: float) -> str:
    """Name the largest city close to an airport."""
    width = 0.7 / max(0.2, math.cos(math.radians(latitude)))
    near = [
        city
        for city in cities
        if abs(city[2] - latitude) < 0.7 and abs(city[3] - longitude) < width
    ]
    return max(near, key=lambda city: city[4])[0] if near else ""


def read_airports(path: Path, cities: list[City], countries: dict[str, str]) -> list:
    airports = []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if (
                len(row["iata_code"]) != 3
                or row["scheduled_service"] != "yes"
                or row["type"] not in ("large_airport", "medium_airport")
            ):
                continue
            latitude, longitude = (
                float(row["latitude_deg"]),
                float(row["longitude_deg"]),
            )
            town = plain(row["municipality"]).split(" (")[0]
            country = row["iso_country"]
            airports.append(
                [
                    row["iata_code"].lower(),
                    town or served(cities, latitude, longitude),
                    countries.get(country, country),
                    round(latitude, 2),
                    round(longitude, 2),
                ]
            )
    return sorted(airports)


def main() -> None:
    folder, airports = map(Path, sys.argv[1:])
    countries = {row[0]: row[4] for row in read_rows(folder / "countryInfo.txt")}
    cities = read_cities(folder, countries)
    data = {"cities": cities, "airports": read_airports(airports, cities, countries)}
    OUTPUT.write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    print(f"{len(cities)} cities, {len(data['airports'])} airports")


if __name__ == "__main__":
    main()
