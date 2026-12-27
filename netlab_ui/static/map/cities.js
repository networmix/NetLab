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
 * The cities whose name is what a person typed, then those whose name begins with it, and the airport with this code.
 * A code in capitals is an airport first. Otherwise cities come first: "los" is more often Los Angeles than Lagos.
 */
export function findPlaces({ cities, airports }, typed, most = 6) {
  const query = plain(typed);
  if (!query) return [];
  const whole = [], begun = [], ports = airports.filter(one => one.code === query);
  for (const city of cities) {
    const name = plain(city.name);
    if (name === query) whole.push(city); else if (begun.length < most && name.startsWith(query)) begun.push(city);
  }
  const towns = [...whole, ...begun].slice(0, most);
  return /^[A-Z]{3}$/.test(typed.trim()) ? [...ports, ...towns] : [...towns, ...ports];
}
