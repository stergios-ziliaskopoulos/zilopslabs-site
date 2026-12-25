(function () {
  'use strict';

  var DEFAULTS = {
    volume: 3000,
    resolution: 65,
    errorRate: 1.5,
    errorCost: 50
  };

  var MODELS = {
    kbUpkeepAnnual: 3600,
    flatMonthlyBase: 250,
    perResMonthlySeats: 150,
    perResUnitFee: 0.99,
    hybridMonthlyBase: 400,
    hybridIncludedPerMonth: 1000,
    hybridOverageFee: 0.45
  };

  var numberFmt = new Intl.NumberFormat('en-GB', {
    maximumFractionDigits: 0
  });

  function formatInt(value) {
    return numberFmt.format(Math.round(value));
  }

  function formatEur(value) {
    return numberFmt.format(Math.round(value)) + ' EUR';
  }

  function readClamped(id, min, max, fallback) {
    var el = document.getElementById(id);
    if (!el) {
      return fallback;
    }
    var raw = el.value.trim();
    if (raw === '') {
      return 0;
    }
    var parsed = Number(raw);
    if (!Number.isFinite(parsed)) {
      return fallback;
    }
    if (parsed < min) {
      return min;
    }
    if (parsed > max) {
      return max;
    }
    return parsed;
  }

  function setText(id, text) {
    var el = document.getElementById(id);
    if (el) {
      el.textContent = text;
    }
  }

  function recalculate() {
    var monthlyVolume = readClamped('in-volume', 0, 1000000, DEFAULTS.volume);
    var resolutionPct = readClamped('in-resolution', 0, 100, DEFAULTS.resolution);
    var errorPct = readClamped('in-error-rate', 0, 100, DEFAULTS.errorRate);
    var errorCostEur = readClamped('in-error-cost', 0, 10000, DEFAULTS.errorCost);

    var monthlyResolved = monthlyVolume * (resolutionPct / 100);
    var annualResolved = monthlyResolved * 12;
    var annualErrors = annualResolved * (errorPct / 100);
    var annualErrorCost = annualErrors * errorCostEur;

    // Model A: Flat-rate platform (base subscription + KB upkeep allowance)
    var flatBase = MODELS.flatMonthlyBase * 12;
    var flatPlatform = flatBase + MODELS.kbUpkeepAnnual;
    var flatTotal = flatPlatform + annualErrorCost;

    // Model B: Per-resolution vendor (base seats + per-resolution fee + KB upkeep allowance)
    var perResSeats = MODELS.perResMonthlySeats * 12;
    var perResUsage = annualResolved * MODELS.perResUnitFee;
    var perResPlatform = perResSeats + perResUsage + MODELS.kbUpkeepAnnual;
    var perResTotal = perResPlatform + annualErrorCost;

    // Model C: Hybrid credit-based model (base with included allowance + overage + KB upkeep)
    var hybridBase = MODELS.hybridMonthlyBase * 12;
    var monthlyOverage = Math.max(0, monthlyResolved - MODELS.hybridIncludedPerMonth);
    var hybridOverage = monthlyOverage * 12 * MODELS.hybridOverageFee;
    var hybridPlatform = hybridBase + hybridOverage + MODELS.kbUpkeepAnnual;
    var hybridTotal = hybridPlatform + annualErrorCost;

    // Summary KPIs
    setText('kpi-resolved', formatInt(annualResolved));
    setText('kpi-resolved-sub', formatInt(monthlyResolved) + ' / month at ' + resolutionPct + '% rate');
    setText('kpi-errors', formatInt(annualErrors));
    setText('kpi-errors-sub', 'at ' + errorPct + '% high-impact error rate on resolved requests');
    setText('kpi-error-cost', formatEur(annualErrorCost));
    setText('kpi-error-cost-sub', formatEur(errorCostEur) + ' blended cost per high-impact error');

    // Table outputs: Flat-Rate
    setText('flat-platform', formatEur(flatPlatform));
    setText('flat-detail', formatEur(flatBase) + ' base + ' + formatEur(MODELS.kbUpkeepAnnual) + ' upkeep');
    setText('flat-error', formatEur(annualErrorCost));
    setText('flat-total', formatEur(flatTotal));

    // Table outputs: Per-Resolution
    setText('perres-platform', formatEur(perResPlatform));
    setText('perres-detail', formatEur(perResSeats) + ' seats + ' + formatEur(perResUsage) + ' usage + ' + formatEur(MODELS.kbUpkeepAnnual) + ' upkeep');
    setText('perres-error', formatEur(annualErrorCost));
    setText('perres-total', formatEur(perResTotal));

    // Table outputs: Hybrid
    setText('hybrid-platform', formatEur(hybridPlatform));
    setText('hybrid-detail', formatEur(hybridBase) + ' base + ' + formatEur(hybridOverage) + ' overage + ' + formatEur(MODELS.kbUpkeepAnnual) + ' upkeep');
    setText('hybrid-error', formatEur(annualErrorCost));
    setText('hybrid-total', formatEur(hybridTotal));
  }

  function resetDefaults() {
    var vol = document.getElementById('in-volume');
    var res = document.getElementById('in-resolution');
    var err = document.getElementById('in-error-rate');
    var cost = document.getElementById('in-error-cost');

    if (vol) { vol.value = String(DEFAULTS.volume); }
    if (res) { res.value = String(DEFAULTS.resolution); }
    if (err) { err.value = String(DEFAULTS.errorRate); }
    if (cost) { cost.value = String(DEFAULTS.errorCost); }

    recalculate();
  }

  function init() {
    var inputIds = ['in-volume', 'in-resolution', 'in-error-rate', 'in-error-cost'];
    inputIds.forEach(function (id) {
      var el = document.getElementById(id);
      if (el) {
        el.addEventListener('input', recalculate);
      }
    });

    var resetBtn = document.getElementById('tco-reset');
    if (resetBtn) {
      resetBtn.addEventListener('click', resetDefaults);
    }

    recalculate();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
