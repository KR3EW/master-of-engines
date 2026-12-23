// Sortable table: click a header to sort by that column, click again to reverse.
export function makeSortable(table, { locale = 'en', numeric = true } = {}) {
  const collator = new Intl.Collator(locale, { numeric, sensitivity: 'base' });
  const body = table.tBodies[0];
  let current = { index: -1, ascending: true };

  const valueOf = (row, index) => {
    const cell = row.cells[index];
    return cell?.dataset.sort ?? cell?.textContent.trim() ?? '';
  };

  function sortBy(index) {
    const ascending = current.index === index ? !current.ascending : true;
    const rows = Array.from(body.rows);
    rows.sort((a, b) => {
      const order = collator.compare(valueOf(a, index), valueOf(b, index));
      return ascending ? order : -order;
    });
    body.append(...rows);
    for (const [i, th] of Array.from(table.tHead.rows[0].cells).entries()) {
      if (i === index) th.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
      else th.removeAttribute('aria-sort');
    }
    current = { index, ascending };
  }

  table.tHead.addEventListener('click', (event) => {
    const th = event.target.closest('th');
    if (th && !th.hasAttribute('data-nosort')) sortBy(th.cellIndex);
  });

  return { sortBy, get state() { return { ...current }; } };
}

export async function fetchRows(url, signal) {
  const response = await fetch(url, { signal, headers: { Accept: 'application/json' } });
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  const { items = [], next = null } = await response.json();
  return next ? items.concat(await fetchRows(next, signal)) : items;
}
