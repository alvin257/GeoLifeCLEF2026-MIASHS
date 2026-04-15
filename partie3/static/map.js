/* ═══════════════════════════════════════════════════════════════
   GeoLifeCLEF 2025 — Carte Leaflet
   ═══════════════════════════════════════════════════════════════ */

let allSurveys   = [];
let markers      = [];
let mapLayer     = null;
let selectedSurveyId = null;

// ── Couleur par F1 score ──────────────────────────────────────────
function f1Color(f1) {
  const hue = Math.round(f1 * 120); // 0 = rouge, 120 = vert
  return `hsl(${hue}, 72%, ${f1 < 0.2 ? 50 : 44}%)`;
}

// ── Rayon du marqueur selon niveau de zoom ────────────────────────
function markerRadius(zoom) {
  if (zoom >= 10) return 7;
  if (zoom >= 8)  return 5;
  if (zoom >= 6)  return 4;
  return 3;
}

// ── Initialisation carte ──────────────────────────────────────────
const map = L.map('map', {
  center: [46.5, 10],
  zoom: 4,
  zoomControl: true,
  preferCanvas: true,         // canvas pour performances sur 20k points
});

window.mapInstance = map;

// Tile layer CartoDB Positron (clean, minimal, professionnel)
L.tileLayer('https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png', {
  attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> | CartoDB',
  subdomains: 'abcd',
  maxZoom: 19,
}).addTo(map);

// ── Rendu des markers ─────────────────────────────────────────────
function renderMarkers(surveys) {
  // Supprimer les anciens layers
  if (mapLayer) map.removeLayer(mapLayer);
  markers = [];

  const zoom = map.getZoom();
  const r    = markerRadius(zoom);

  const group = L.layerGroup();

  surveys.forEach(s => {
    const circle = L.circleMarker([s.lat, s.lon], {
      radius:      r,
      fillColor:   f1Color(s.f1_score),
      fillOpacity: 0.82,
      color:       'rgba(255,255,255,0.6)',
      weight:      0.8,
      pane:        'markerPane',
    });

    // Tooltip hover
    circle.bindTooltip(
      `<div style="font-size:12px;font-family:Inter,sans-serif;line-height:1.5">
        <strong>${s.region}</strong> · ${s.country}<br/>
        F1 = <strong style="color:${f1Color(s.f1_score)}">${s.f1_score.toFixed(3)}</strong><br/>
        <span style="color:#64748b">Survey #${s.surveyId}</span>
       </div>`,
      { sticky: true, offset: [10, 0], className: 'leaflet-tooltip-custom' }
    );

    // Click → détail panel
    circle.on('click', () => openSurveyDetail(s));

    circle._surveyData = s;
    markers.push(circle);
    group.addLayer(circle);
  });

  mapLayer = group;
  group.addTo(map);
  updateMapCount(surveys.length);
}

// Mettre à jour le rayon des markers au zoom
map.on('zoomend', () => {
  const r = markerRadius(map.getZoom());
  markers.forEach(m => m.setRadius(r));
});

// ── Détail d'un survey ────────────────────────────────────────────
async function openSurveyDetail(survey) {
  selectedSurveyId = survey.surveyId;
  const panel = document.getElementById('survey-detail');
  const content = document.getElementById('detail-content');

  panel.classList.remove('hidden');

  // Skeleton pendant le chargement
  content.innerHTML = `
    <div class="skeleton-block"></div>
    <div class="skeleton-block short"></div>
    <div class="skeleton-block"></div>
  `;

  try {
    const res  = await fetch(`/api/survey/${survey.surveyId}`);
    const data = await res.json();

    if (data.error) {
      content.innerHTML = `<div style="color:#ef4444;font-size:13px">${data.error}</div>`;
      return;
    }

    const f1    = data.performance.f1_score;
    const color = f1Color(f1);
    const tier  = data.performance.tier;
    const tierBadgeColor = tier === 'bon' ? '#16a34a' : tier === 'moyen' ? '#f59e0b' : '#ef4444';

    const tab = (data.modal_analysis.scores.tabular * 100).toFixed(0);
    const ls  = (data.modal_analysis.scores.landsat  * 100).toFixed(0);
    const sen = (data.modal_analysis.scores.sentinel * 100).toFixed(0);
    const total = +tab + +ls + +sen || 100;

    content.innerHTML = `
      <div class="detail-id">#${data.surveyId} · ${data.location.lat.toFixed(3)}°N ${data.location.lon.toFixed(3)}°E</div>
      <div class="detail-region">
        ${data.location.region}
        <span style="background:${tierBadgeColor}20;color:${tierBadgeColor};font-size:11px;padding:2px 8px;border-radius:12px;margin-left:6px;font-weight:600">${tier}</span>
      </div>

      <div class="detail-f1-row">
        <span style="font-size:12px;color:#64748b;font-weight:500">Score F1</span>
        <span class="detail-f1-value" style="color:${color}">${f1.toFixed(3)}</span>
      </div>
      <div class="detail-f1-bar">
        <div class="detail-f1-fill" style="width:${(f1*100).toFixed(1)}%;background:${color}"></div>
      </div>
      <div style="font-size:11px;color:#64748b;margin-bottom:12px">
        ${data.performance.n_correct}/${data.performance.n_true} espèces correctes · ${data.performance.n_pred} prédites
      </div>

      <div style="font-size:12px;font-weight:600;color:#64748b;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:8px">Modalités</div>
      <div class="modal-bars">
        ${buildModalBar('Tabulaire', tab, total, '#0284c7')}
        ${buildModalBar('Landsat',   ls,  total, '#7c3aed')}
        ${buildModalBar('Sentinel',  sen, total, '#16a34a')}
      </div>

      <div class="detail-ecology">
        ${data.performance.interpretation}
      </div>
    `;
  } catch (err) {
    content.innerHTML = `<div style="color:#ef4444;font-size:13px">Erreur : ${err.message}</div>`;
  }
}

function buildModalBar(label, value, total, color) {
  const pct = total > 0 ? ((value / total) * 100).toFixed(0) : 0;
  return `
    <div class="modal-bar-row">
      <div class="modal-bar-label">${label}</div>
      <div class="modal-bar-track">
        <div class="modal-bar-fill" style="width:${pct}%;background:${color}"></div>
      </div>
      <div class="modal-bar-pct">${pct}%</div>
    </div>`;
}

// ── Bouton "Analyser avec l'IA" ───────────────────────────────────
document.getElementById('btn-ask-survey').addEventListener('click', () => {
  if (!selectedSurveyId) return;
  // Basculer vers l'onglet chat et pré-remplir la question
  document.querySelector('[data-tab="chat"]').click();
  const input = document.getElementById('chat-input');
  input.value = `Explique le survey ${selectedSurveyId} en termes écologiques.`;
  input.focus();
  input.dispatchEvent(new Event('input'));
});

// ── Compteur de surveys ───────────────────────────────────────────
function updateMapCount(n) {
  const allN = allSurveys.length;
  document.getElementById('map-count').textContent =
    n === allN
      ? `${allN.toLocaleString('fr-FR')} surveys affichés`
      : `${n.toLocaleString('fr-FR')} / ${allN.toLocaleString('fr-FR')} surveys`;
}

// ── Filtres ───────────────────────────────────────────────────────
document.getElementById('filter-f1-min').addEventListener('input', e => {
  document.getElementById('f1-min-val').textContent = parseFloat(e.target.value).toFixed(2);
});

document.getElementById('filter-f1-max').addEventListener('input', e => {
  document.getElementById('f1-max-val').textContent = parseFloat(e.target.value).toFixed(2);
});

document.getElementById('btn-apply-filters').addEventListener('click', applyFilters);
document.getElementById('btn-reset-filters').addEventListener('click', () => {
  document.getElementById('filter-region').value  = '';
  document.getElementById('filter-country').value = '';
  document.getElementById('filter-f1-min').value  = 0;
  document.getElementById('filter-f1-max').value  = 1;
  document.getElementById('f1-min-val').textContent = '0.00';
  document.getElementById('f1-max-val').textContent = '1.00';
  renderMarkers(allSurveys);
});

function applyFilters() {
  const region  = document.getElementById('filter-region').value;
  const country = document.getElementById('filter-country').value;
  const fMin    = parseFloat(document.getElementById('filter-f1-min').value);
  const fMax    = parseFloat(document.getElementById('filter-f1-max').value);

  const filtered = allSurveys.filter(s =>
    (!region  || s.region === region) &&
    (!country || s.country === country) &&
    s.f1_score >= fMin &&
    s.f1_score <= fMax
  );

  renderMarkers(filtered);
}

// ── Chargement initial ────────────────────────────────────────────
async function loadData() {
  try {
    // Stats
    const statsRes = await fetch('/api/stats');
    const stats    = await statsRes.json();

    if (!stats.error) {
      document.getElementById('stat-surveys').querySelector('.stat-value').textContent =
        stats.n_surveys.toLocaleString('fr-FR');
      document.getElementById('stat-f1').querySelector('.stat-value').textContent =
        stats.f1_mean.toFixed(3);
      document.getElementById('stat-countries').querySelector('.stat-value').textContent =
        stats.n_countries;
      document.getElementById('stat-best').querySelector('.stat-value').textContent =
        stats.best_region || '—';
    }

    // Filtres dynamiques
    const filtersRes = await fetch('/api/filters');
    const filters    = await filtersRes.json();

    if (!filters.error) {
      const regionSel  = document.getElementById('filter-region');
      const countrySel = document.getElementById('filter-country');

      filters.regions.forEach(r => {
        const opt = document.createElement('option');
        opt.value = r; opt.textContent = r;
        regionSel.appendChild(opt);
      });

      filters.countries.forEach(c => {
        const opt = document.createElement('option');
        opt.value = c; opt.textContent = c;
        countrySel.appendChild(opt);
      });
    }

    // Surveys
    const surveysRes = await fetch('/api/surveys');
    const surveysData = await surveysRes.json();

    document.getElementById('map-loader').classList.add('hidden');

    if (surveysData.error) {
      document.getElementById('map-loader').classList.remove('hidden');
      document.getElementById('map-loader').innerHTML =
        `<span style="color:#f59e0b;font-size:13px">Mode démo — données non disponibles en local.<br>Lance l'app sur rtx4 pour voir les surveys.</span>`;
      return;
    }

    allSurveys = surveysData;
    renderMarkers(allSurveys);

  } catch (err) {
    document.getElementById('map-loader').innerHTML =
      `<span style="color:#ef4444">Erreur : ${err.message}</span>`;
  }
}

loadData();
