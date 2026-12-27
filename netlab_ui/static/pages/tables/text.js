export const text = {
  title: "Tables", back: "Results", none: "Open a run record or study plan to see its tables", loading: "Reading results…",
  preparingLoads: "Preparing link loads…",
  showDirections: "Show directions",
  question: "Question", columns: "Pivot by", noPivot: "None", value: "Value", all: "All", csv: "CSV",
  group: count => count ? `Group by (${count})` : "Group by",
  filters: "Filters", filterColumn: "Filter column", filterValue: "Filter value", apply: "Apply filter",
  filterChoices: "Choose a value", choice: (value, rows) => `${value} (${rows})`,
  emptyColumns: "No values", measureFilter: ">= 10",
  remove: label => `Remove filter ${label}`, clear: "Clear filters", reload: "Reload table",
  missing: count => `Missing results (${count})`, matched: (matched, available) => `${matched} of ${available} source rows match`,
  pages: "Table pages", previous: "Previous", next: "Next", empty: "No matching rows",
  page: (first, last, total) => `${first}–${last} of ${total} rows`,
};
