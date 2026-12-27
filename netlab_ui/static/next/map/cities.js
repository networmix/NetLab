// Cities and airports by name. The data and their licences are described in ui/cities/LICENSE.txt.
let loading;

/** Every city from the largest to the smallest, and every airport. They are read once. */
export const loadCities = () => loading ??= fetch(new URL("cities.json", import.meta.url)).then(answer => answer.json()).then(readCities)
  .catch(error => { loading = undefined; throw error; });

export const readCities = data => ({
  cities: data.cities.map(([name, area, lat, lon, people]) => ({ name, area, lat, lon, people })),
  airports: data.airports.map(([code, city, area, lat, lon]) => ({ code, city, area, lat, lon })),
});

const plain = said => said.normalize("NFKD").replace(/\p{M}/gu, "").toLowerCase().replace(/-/g, " ").trim();

/**
 * The cities whose name begins with what a person typed, and the airport with this code. A code in capitals is an
 * airport first. Otherwise cities come first: "los" is more often Los Angeles than Lagos.
 */
export function findPlaces({ cities, airports }, typed, most = 6) {
  const query = plain(typed);
  if (!query) return [];
  const towns = [], ports = airports.filter(one => one.code === query);
  for (const city of cities) {
    if (towns.length === most) break;
    if (plain(city.name).startsWith(query)) towns.push(city);
  }
  return /^[A-Z]{3}$/.test(typed.trim()) ? [...ports, ...towns] : [...towns, ...ports];
}
