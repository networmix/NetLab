export const text = {
  title: "Tables", back: "Results", none: "Open a study plan to see its tables", loading: "Reading records…",
  question: "Question", columns: "Pivot by", value: "Value", all: "All", csv: "CSV",
  group: count => count ? `Group by (${count})` : "Group by",
  filters: "Filters", filterColumn: "Filter column", filterValue: "Filter value", apply: "Apply filter",
  remove: label => `Remove filter ${label}`, clear: "Clear filters", reload: "Reload table",
  missing: count => `Missing results (${count})`, matched: (matched, available) => `${matched} of ${available} matching source rows`,
  pages: "Table pages", previous: "Previous", next: "Next", empty: "No matching rows",
  page: (first, last, total) => `${first}–${last} of ${total} rows`,
};
