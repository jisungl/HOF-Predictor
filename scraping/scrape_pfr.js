// Scrape passing, rushing, and Hall of Fame data from Pro-Football-Reference.com. these are saved to ../data/raw/. 
// Access by:
// 1. Open https://www.pro-football-reference.com/years/2024/passing.htm in Chrome.
// 2. Open DevTools (F12) > Console, paste this file and press Enter (takes a few mins)
// 3. When finished, click each download button in top-right.


const CONFIG = {
  firstSeason: 1960,   // earliest season fetched (only used to detect pre-1970 debuts)
  lastSeason: 2025,    // last completed season
  aflSeasons: [1960, 1961, 1962, 1963, 1964, 1965, 1966, 1967, 1968, 1969],
  minDebut: 1970,      // keep only players whose first season is this or later
  delayMs: 4000,       // pause between page requests (PFR allows 20/minute)
};

// Columns pulled from each passing table (PFR's data-stat names).
const STAT_COLS = [
  'name_display', 'age', 'team_name_abbr', 'pos', 'games', 'games_started', 'qb_rec',
  'pass_cmp', 'pass_att', 'pass_yds', 'pass_td', 'pass_int', 'pass_long', 'pass_rating',
  'pass_sacked', 'pass_sacked_yds', 'comebacks', 'gwd', 'awards',
];
const HOF_COLS = ['player_id', 'player', 'pos', 'year_induction', 'year_min', 'year_max',
                  'all_pros_first_team', 'pro_bowls'];

const SB_COLS = ['season', 'superbowl', 'game_date', 'side', 'team_code', 'result',
                 'player_id', 'player', 'pass_att'];
const RUSH_COLS = [
  'name_display', 'age', 'team_name_abbr', 'pos', 'games', 'games_started',
  'rush_att', 'rush_yds', 'rush_td', 'rush_long', 'fumbles',
];
const RUSH_FIRST_SEASON = 1970;   // rushing is only kept for QBs in the passing data (all 1970+ debuts)

// Results live on window so rerunning the script resumes instead of starting over.
window.PFR = window.PFR || {
  regular: [], playoffs: [], hof: [], superBowls: [], rushRegular: [], rushPlayoffs: [], done: {},
};
PFR.rushRegular = PFR.rushRegular || [];
PFR.rushPlayoffs = PFR.rushPlayoffs || [];

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// PFR hides some tables inside HTML comments; removing the markers exposes them.
function parseHTML(html) {
  return new DOMParser().parseFromString(html.replace(/<!--|-->/g, ''), 'text/html');
}

// Player ID from a link like /players/M/MannPe00.htm -> "MannPe00"
function playerId(cell) {
  const a = cell && cell.querySelector('a');
  const m = a && a.getAttribute('href').match(/\/players\/\w\/([\w.]+)\.htm/);
  return m ? m[1] : null;
}

// Read one stats table, e.g. #passing (regular season) or #passing_post (playoffs).
function readTable(doc, tableId, year, league, cols = STAT_COLS) {
  const table = doc.querySelector(`table#${tableId}`);
  if (!table) return [];
  const rows = [];
  for (const tr of table.querySelectorAll('tbody tr')) {
    if (tr.classList.contains('thead')) continue;               // repeated header rows
    const id = playerId(tr.querySelector('[data-stat=name_display]'));
    if (!id) continue;                                          // league-average rows have no link
    const row = { year, league, player_id: id };
    for (const c of cols) {
      const td = tr.querySelector(`[data-stat=${c}]`);
      row[c] = td ? td.textContent.trim() : '';
    }
    rows.push(row);
  }
  return rows;
}

async function fetchDoc(url) {
  const r = await fetch(url, { credentials: 'include' });
  if (r.status !== 200) throw new Error(`HTTP ${r.status} for ${url}`);
  return parseHTML(await r.text());
}

// 1 + 2: regular-season and playoff passing, both read from each season's passing page.
async function scrapeSeasons() {
  const pages = [];
  for (let y = CONFIG.firstSeason; y <= CONFIG.lastSeason; y++) pages.push([y, 'NFL']);
  for (const y of CONFIG.aflSeasons) pages.push([y, 'AFL']);

  for (const [year, league] of pages) {
    const key = `${year}_${league}`;
    if (PFR.done[key]) continue;                                // already fetched (resume)
    const url = league === 'AFL' ? `/years/${year}_AFL/passing.htm` : `/years/${year}/passing.htm`;
    const doc = await fetchDoc(url);
    const reg = readTable(doc, 'passing', year, league);
    const post = readTable(doc, 'passing_post', year, league);
    PFR.regular.push(...reg);
    PFR.playoffs.push(...post);
    PFR.done[key] = true;
    console.log(`${key}: ${reg.length} regular-season rows, ${post.length} playoff rows`);
    await sleep(CONFIG.delayMs);
  }
}

// 3: Hall of Fame players.
async function scrapeHOF() {
  const doc = await fetchDoc('/hof/');
  const table = doc.querySelector('table#hof_players');
  PFR.hof = [];
  for (const tr of table.querySelectorAll('tbody tr')) {
    const id = playerId(tr.querySelector('[data-stat=player]'));
    if (!id) continue;
    const row = { player_id: id };
    for (const td of tr.children) row[td.getAttribute('data-stat')] = td.textContent.trim();
    PFR.hof.push(row);
  }
  console.log(`HOF: ${PFR.hof.length} players`);
}

// 4: Starting QB of each Super Bowl and whether his team won.
// The box score's home_starters / vis_starters tables name each team's starting QB.
// The box score's scorebox lists the visiting team first and the home team second, each
// linking its team page (e.g. /teams/sea/2025.htm -> "sea"). The Super Bowl list links the
// winner's team page the same way, so the starter whose team code matches the winner's won.
// (The box-score URL's ending is NOT reliable for this: Super Bowl VII's URL ends in "mia",
// but PFR lists Miami as the visiting team.)
async function scrapeSuperBowls() {
  const list = await fetchDoc('/super-bowl/');
  const games = [];
  for (const tr of list.querySelector('table').querySelectorAll('tbody tr')) {
    const box = tr.querySelector('[data-stat=superbowl] a')?.getAttribute('href');
    const winner = tr.querySelector('[data-stat=sb_winner] a')?.getAttribute('href');
    if (!box || !winner) continue;
    const [, winCode, season] = winner.match(/\/teams\/(\w+)\/(\d{4})\.htm/);
    if (+season < CONFIG.minDebut) continue;               // only Super Bowls from the 1970 season on
    games.push({
      season: +season,
      superbowl: tr.querySelector('[data-stat=superbowl]').textContent.trim(),
      game_date: tr.querySelector('[data-stat=game_date]').textContent.trim(),
      box, winCode,
    });
  }

  PFR.superBowls = [];
  for (const g of games) {
    await sleep(CONFIG.delayMs);
    const doc = await fetchDoc(g.box);

    // pass attempts by player, for reference
    const att = {};
    for (const tr of doc.querySelectorAll('table#player_offense tbody tr')) {
      const id = playerId(tr.querySelector('[data-stat=player]'));
      if (id) att[id] = tr.querySelector('[data-stat=pass_att]')?.textContent.trim() || '0';
    }

    // scorebox order: [visiting team, home team]
    const codes = [...doc.querySelectorAll('.scorebox > div')].slice(0, 2)
      .map((d) => d.querySelector('strong a')?.getAttribute('href').match(/\/teams\/(\w+)\//)[1]);
    const teamOf = { vis: codes[0], home: codes[1] };

    for (const side of ['home', 'vis']) {
      const teamCode = teamOf[side];
      for (const tr of doc.querySelectorAll(`table#${side}_starters tbody tr`)) {
        if (!/QB/.test(tr.textContent)) continue;
        const cell = tr.querySelector('[data-stat=player]');
        const id = playerId(cell);
        if (!id) continue;
        PFR.superBowls.push({
          season: g.season, superbowl: g.superbowl, game_date: g.game_date, side,
          team_code: teamCode, result: teamCode === g.winCode ? 'W' : 'L',
          player_id: id, player: cell.textContent.trim(), pass_att: att[id] ?? '',
        });
      }
    }
    console.log(`Super Bowl ${g.superbowl}: done`);
  }
}

// 5: Rushing stats and fumbles, from each season's rushing page
// (#rushing = regular season, #rushing_post = playoffs).
async function scrapeRushing() {
  for (let year = RUSH_FIRST_SEASON; year <= CONFIG.lastSeason; year++) {
    const key = `rush_${year}`;
    if (PFR.done[key]) continue;                                // already fetched (resume)
    const doc = await fetchDoc(`/years/${year}/rushing.htm`);
    const reg = readTable(doc, 'rushing', year, 'NFL', RUSH_COLS);
    const post = readTable(doc, 'rushing_post', year, 'NFL', RUSH_COLS);
    PFR.rushRegular.push(...reg);
    PFR.rushPlayoffs.push(...post);
    PFR.done[key] = true;
    console.log(`${key}: ${reg.length} regular-season rows, ${post.length} playoff rows`);
    await sleep(CONFIG.delayMs);
  }
}

// Keep only players whose first season (regular or playoff) is minDebut or later.
function applyDebutFilter() {
  const first = {};
  for (const r of [...PFR.regular, ...PFR.playoffs]) {
    first[r.player_id] = Math.min(first[r.player_id] ?? Infinity, r.year);
  }
  const keep = (r) => first[r.player_id] >= CONFIG.minDebut;
  // Rushing pages list every ball carrier; keep only players who are in the kept passing data.
  const passers = new Set(PFR.regular.filter(keep).map((r) => r.player_id));
  const isPasser = (r) => passers.has(r.player_id);
  return {
    regular: PFR.regular.filter(keep),
    playoffs: PFR.playoffs.filter(keep),
    superBowls: PFR.superBowls.filter(keep),
    rushRegular: PFR.rushRegular.filter(isPasser),
    rushPlayoffs: PFR.rushPlayoffs.filter(isPasser),
  };
}

function toCSV(rows, cols) {
  const esc = (v) => {
    v = String(v ?? '');
    return /[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v;
  };
  return [cols.join(','), ...rows.map((r) => cols.map((c) => esc(r[c])).join(','))].join('\n');
}

function download(text, filename) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' }));
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

// Chrome blocks several automatic downloads from one page, so each file gets its own button.
function showDownloadPanel(data) {
  document.getElementById('pfr-download-panel')?.remove();
  const panel = document.createElement('div');
  panel.id = 'pfr-download-panel';
  panel.style.cssText = 'position:fixed;top:12px;right:12px;z-index:99999;background:#fff;'
    + 'border:2px solid #333;padding:12px;font:14px sans-serif;display:flex;flex-direction:column;gap:8px';
  const cols = ['year', 'league', 'player_id', ...STAT_COLS];
  const rushCols = ['year', 'league', 'player_id', ...RUSH_COLS];
  const files = [
    ['pfr_regular_season_passing.csv', () => toCSV(data.regular, cols), data.regular.length],
    ['pfr_playoff_passing.csv', () => toCSV(data.playoffs, cols), data.playoffs.length],
    ['pfr_hof_players.csv', () => toCSV(PFR.hof, HOF_COLS), PFR.hof.length],
    ['pfr_super_bowl_qbs.csv', () => toCSV(data.superBowls, SB_COLS), data.superBowls.length],
    ['pfr_regular_season_rushing.csv', () => toCSV(data.rushRegular, rushCols), data.rushRegular.length],
    ['pfr_playoff_rushing.csv', () => toCSV(data.rushPlayoffs, rushCols), data.rushPlayoffs.length],
  ];
  for (const [name, make, n] of files) {
    const b = document.createElement('button');
    b.textContent = `Download ${name} (${n} rows)`;
    b.style.cssText = 'padding:6px 10px;cursor:pointer';
    b.onclick = () => download(make(), name);
    panel.appendChild(b);
  }
  document.body.appendChild(panel);
}

async function main() {
  console.log('Scraping seasons...');
  await scrapeSeasons();
  await sleep(CONFIG.delayMs);
  await scrapeHOF();
  await sleep(CONFIG.delayMs);
  await scrapeSuperBowls();
  await sleep(CONFIG.delayMs);
  await scrapeRushing();
  const data = applyDebutFilter();
  console.log(`Kept ${data.regular.length} regular-season rows and ${data.playoffs.length} `
    + `playoff rows for players who debuted in ${CONFIG.minDebut} or later.`);
  showDownloadPanel(data);
  console.log('Done. Click the buttons in the top-right corner to download the CSVs.');
}

main().catch((e) => console.error('Scrape stopped:', e.message, '- rerun the script to resume.'));
