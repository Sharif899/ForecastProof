"use strict";

/* ForecastProof console. Real client side checks, no upload, no tracking.
   The same definitions as the Python library: accuracy, precision, recall,
   F1, ROC AUC by ranks, Brier score and expected calibration error. */

const state = { result: null };

function seededRandom(seed) {
  let value = seed >>> 0;
  return function next() {
    value = (value * 1664525 + 1013904223) >>> 0;
    return value / 4294967296;
  };
}

function syntheticSample(rows) {
  const random = seededRandom(42);
  const groups = ["North", "South", "East", "West"];
  const lines = ["actual,prediction,probability,group"];
  for (let index = 0; index < rows; index += 1) {
    const group = groups[index % groups.length];
    const signal = random() * 0.72 + (group === "South" ? 0.08 : 0) + (group === "West" ? -0.05 : 0);
    const probability = Math.min(0.98, Math.max(0.02, signal + (random() - 0.5) * 0.18));
    const actual = random() < probability ? 1 : 0;
    const prediction = probability >= 0.5 ? 1 : 0;
    lines.push([actual, prediction, probability.toFixed(4), group].join(","));
  }
  return lines.join("\n");
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let cell = "";
  let quoted = false;
  const source = String(text || "").replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  for (let index = 0; index < source.length; index += 1) {
    const char = source[index];
    if (quoted) {
      if (char === '"' && source[index + 1] === '"') {
        cell += '"';
        index += 1;
      } else if (char === '"') {
        quoted = false;
      } else {
        cell += char;
      }
    } else if (char === '"') {
      quoted = true;
    } else if (char === ",") {
      row.push(cell.trim());
      cell = "";
    } else if (char === "\n") {
      row.push(cell.trim());
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += char;
    }
  }
  if (quoted) throw new Error("CSV has an unclosed quoted field.");
  if (cell.length || row.length) {
    row.push(cell.trim());
    rows.push(row);
  }
  const clean = rows.filter((item) => item.some((value) => value !== ""));
  if (clean.length < 2) throw new Error("CSV needs a header row and at least one data row.");
  const headers = clean[0].map((header) => header.trim().toLowerCase());
  if (new Set(headers).size !== headers.length) throw new Error("CSV header has duplicate column names.");
  return clean.slice(1).map((values, index) => {
    if (values.length > headers.length) throw new Error("Row " + (index + 2) + " has more fields than the header.");
    const record = {};
    headers.forEach((header, position) => {
      record[header] = values[position] === undefined ? "" : values[position];
    });
    return { record, headers };
  });
}

function isMissing(value) {
  return value === undefined || value === null || ["", "na", "n/a", "null", "none", "nan"].includes(String(value).trim().toLowerCase());
}

function toNumber(value, label) {
  const number = Number(value);
  if (!Number.isFinite(number)) throw new Error(label + " must be numeric, found " + value + ".");
  return number;
}

function ratio(numerator, denominator) {
  return denominator === 0 ? 0 : numerator / denominator;
}

function mean(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function ranks(values) {
  const ordered = values.map((value, index) => [value, index]).sort((a, b) => a[0] - b[0]);
  const result = new Array(values.length).fill(0);
  let index = 0;
  while (index < ordered.length) {
    let end = index;
    while (end + 1 < ordered.length && ordered[end + 1][0] === ordered[index][0]) end += 1;
    const average = (index + end) / 2 + 1;
    for (let position = index; position <= end; position += 1) result[ordered[position][1]] = average;
    index = end + 1;
  }
  return result;
}

function rocAuc(actual, scores) {
  const positives = actual.filter((value) => value === 1).length;
  const negatives = actual.length - positives;
  if (!positives || !negatives) return null;
  const ranked = ranks(scores);
  let rankSum = 0;
  actual.forEach((value, index) => {
    if (value === 1) rankSum += ranked[index];
  });
  return (rankSum - (positives * (positives + 1)) / 2) / (positives * negatives);
}

function calibration(actual, scores, bins) {
  const table = [];
  let ece = 0;
  for (let bin = 0; bin < bins; bin += 1) {
    const low = bin / bins;
    const high = (bin + 1) / bins;
    const members = actual
      .map((value, index) => [value, scores[index]])
      .filter((pair) => (pair[1] >= low && pair[1] < high) || (bin === bins - 1 && pair[1] === 1));
    if (!members.length) {
      table.push({ bin, low, high, count: 0, meanProbability: null, observedRate: null, gap: null });
      continue;
    }
    const meanProbability = mean(members.map((pair) => pair[1]));
    const observedRate = mean(members.map((pair) => pair[0]));
    const gap = Math.abs(meanProbability - observedRate);
    ece += (members.length / actual.length) * gap;
    table.push({ bin, low, high, count: members.length, meanProbability, observedRate, gap });
  }
  return { bins: table, ece };
}

function analyse(records, threshold, bins) {
  if (!records.length) throw new Error("No data rows found.");
  const headers = records[0].headers;
  if (!headers.includes("actual") || !headers.includes("prediction")) {
    throw new Error("CSV must include actual and prediction columns.");
  }
  const rows = records.map((item) => item.record);
  const actual = rows.map((row, index) => {
    const value = toNumber(row.actual, "actual on row " + (index + 2));
    if (value !== 0 && value !== 1) throw new Error("actual must be 0 or 1 for this console.");
    return value;
  });
  const prediction = rows.map((row, index) => {
    const value = toNumber(row.prediction, "prediction on row " + (index + 2));
    if (value !== 0 && value !== 1) throw new Error("prediction must be 0 or 1 for this console.");
    return value;
  });
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  actual.forEach((value, index) => {
    if (value === 1 && prediction[index] === 1) tp += 1;
    else if (value === 0 && prediction[index] === 1) fp += 1;
    else if (value === 0 && prediction[index] === 0) tn += 1;
    else fn += 1;
  });
  const precision = ratio(tp, tp + fp);
  const recall = ratio(tp, tp + fn);
  const specificity = ratio(tn, tn + fp);
  const result = {
    rows: rows.length,
    threshold,
    accuracy: ratio(tp + tn, rows.length),
    balancedAccuracy: (recall + specificity) / 2,
    precision,
    recall,
    specificity,
    f1: ratio(2 * precision * recall, precision + recall),
    confusion: { truePositive: tp, falsePositive: fp, trueNegative: tn, falseNegative: fn },
    baseRate: mean(actual),
    predictedPositiveRate: mean(prediction),
    rocAuc: null,
    brier: null,
    logLoss: null,
    ece: null,
    calibrationBins: [],
    slices: [],
    quality: qualityReport(rows, headers),
  };
  if (headers.includes("probability")) {
    const scores = rows.map((row, index) => {
      if (isMissing(row.probability)) throw new Error("probability is missing on row " + (index + 2) + ".");
      const value = toNumber(row.probability, "probability on row " + (index + 2));
      if (value < 0 || value > 1) throw new Error("probability must lie between 0 and 1.");
      return value;
    });
    result.rocAuc = rocAuc(actual, scores);
    result.brier = mean(scores.map((score, index) => (score - actual[index]) ** 2));
    result.logLoss = -mean(
      scores.map((score, index) => {
        const clipped = Math.min(1 - 1e-15, Math.max(1e-15, score));
        return actual[index] * Math.log(clipped) + (1 - actual[index]) * Math.log(1 - clipped);
      })
    );
    const calibrationResult = calibration(actual, scores, bins);
    result.ece = calibrationResult.ece;
    result.calibrationBins = calibrationResult.bins;
    const thresholdPrediction = scores.map((score) => (score >= threshold ? 1 : 0));
    result.thresholdAccuracy = ratio(
      thresholdPrediction.filter((value, index) => value === actual[index]).length,
      rows.length
    );
  }
  if (headers.includes("group")) {
    const groups = new Map();
    rows.forEach((row, index) => {
      const label = isMissing(row.group) ? "missing" : String(row.group);
      if (!groups.has(label)) groups.set(label, []);
      groups.get(label).push(index);
    });
    result.slices = Array.from(groups.entries())
      .map(([label, indices]) => {
        const correct = indices.filter((index) => actual[index] === prediction[index]).length;
        const positives = indices.filter((index) => actual[index] === 1);
        const caught = positives.filter((index) => prediction[index] === 1).length;
        return {
          group: label,
          support: indices.length,
          accuracy: ratio(correct, indices.length),
          actualPositiveRate: ratio(positives.length, indices.length),
          predictedPositiveRate: ratio(indices.filter((index) => prediction[index] === 1).length, indices.length),
          recall: ratio(caught, positives.length),
          reliable: indices.length >= 30,
        };
      })
      .sort((a, b) => a.accuracy - b.accuracy);
    const reliable = result.slices.filter((item) => item.reliable);
    const pool = reliable.length ? reliable : result.slices;
    result.sliceAccuracyGap = Math.max(...pool.map((item) => item.accuracy)) - Math.min(...pool.map((item) => item.accuracy));
  }
  return result;
}

function qualityReport(rows, headers) {
  return headers.map((header) => {
    const values = rows.map((row) => row[header]);
    const present = values.filter((value) => !isMissing(value));
    const numbers = present.map((value) => Number(value)).filter((value) => Number.isFinite(value));
    const unique = new Set(present.map(String)).size;
    const report = {
      column: header,
      missing: values.length - present.length,
      missingRate: ratio(values.length - present.length, values.length),
      unique,
      constant: unique <= 1,
    };
    if (present.length && numbers.length === present.length) {
      report.mean = mean(numbers);
      report.min = Math.min(...numbers);
      report.max = Math.max(...numbers);
    }
    return report;
  });
}

function format(value) {
  if (value === null || value === undefined) return "not available";
  if (typeof value === "number") return value.toFixed(4);
  return String(value);
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function metricCard(label, value) {
  return '<div class="metric"><span>' + escapeHtml(label) + "</span><strong>" + escapeHtml(format(value)) + "</strong></div>";
}

function render(result) {
  const headline = document.getElementById("headline");
  headline.innerHTML = [
    metricCard("Rows", result.rows),
    metricCard("Accuracy", result.accuracy),
    metricCard("Balanced accuracy", result.balancedAccuracy),
    metricCard("Precision", result.precision),
    metricCard("Recall", result.recall),
    metricCard("F1", result.f1),
    metricCard("ROC AUC", result.rocAuc),
    metricCard("Brier", result.brier),
    metricCard("Log loss", result.logLoss),
    metricCard("ECE", result.ece),
  ].join("");
  const c = result.confusion;
  document.getElementById("confusion").innerHTML =
    "<table><thead><tr><th></th><th>Predicted 0</th><th>Predicted 1</th></tr></thead><tbody>" +
    "<tr><th>Actual 0</th><td>" + c.trueNegative + "</td><td>" + c.falsePositive + "</td></tr>" +
    "<tr><th>Actual 1</th><td>" + c.falseNegative + "</td><td>" + c.truePositive + "</td></tr>" +
    "</tbody></table><p>Base rate " + format(result.baseRate) + ". Predicted positive rate " + format(result.predictedPositiveRate) + ".</p>";
  const calibrationBox = document.getElementById("calibration");
  if (result.calibrationBins.length) {
    calibrationBox.innerHTML =
      "<table><thead><tr><th>Bin</th><th>Count</th><th>Mean probability</th><th>Observed rate</th><th>Gap</th></tr></thead><tbody>" +
      result.calibrationBins
        .map(
          (item) =>
            "<tr><td>" + format(item.low) + " to " + format(item.high) + "</td><td>" + item.count + "</td><td>" +
            format(item.meanProbability) + "</td><td>" + format(item.observedRate) + "</td><td>" + format(item.gap) + "</td></tr>"
        )
        .join("") +
      "</tbody></table>";
  } else {
    calibrationBox.innerHTML = "<p>Add a probability column to measure calibration.</p>";
  }
  const sliceBox = document.getElementById("slices");
  if (result.slices.length) {
    sliceBox.innerHTML =
      "<p>Accuracy gap across reliable slices: <strong>" + format(result.sliceAccuracyGap) + "</strong>. Slices under 30 rows are flagged.</p>" +
      "<table><thead><tr><th>Group</th><th>Support</th><th>Accuracy</th><th>Recall</th><th>Actual positive</th><th>Predicted positive</th><th>Reading</th></tr></thead><tbody>" +
      result.slices
        .map(
          (item) =>
            "<tr><td>" + escapeHtml(item.group) + "</td><td>" + item.support + "</td><td>" + format(item.accuracy) +
            '</td><td>' + format(item.recall) + "</td><td>" + format(item.actualPositiveRate) + "</td><td>" +
            format(item.predictedPositiveRate) + "</td><td>" + (item.reliable ? "reliable support" : "small slice") + "</td></tr>"
        )
        .join("") +
      "</tbody></table>";
  } else {
    sliceBox.innerHTML = "<p>Add a group column to measure slice gaps.</p>";
  }
  document.getElementById("quality").innerHTML =
    "<table><thead><tr><th>Column</th><th>Missing</th><th>Missing rate</th><th>Unique</th><th>Mean</th><th>Range</th></tr></thead><tbody>" +
    result.quality
      .map(
        (item) =>
          "<tr><td>" + escapeHtml(item.column) + "</td><td>" + item.missing + "</td><td>" + format(item.missingRate) +
          "</td><td>" + item.unique + "</td><td>" + format(item.mean) + "</td><td>" +
          (item.min === undefined ? "not numeric" : format(item.min) + " to " + format(item.max)) + "</td></tr>"
      )
      .join("") +
    "</tbody></table>";
}

function runChecks() {
  const status = document.getElementById("status");
  try {
    const text = document.getElementById("csvInput").value;
    const threshold = Number(document.getElementById("thresholdInput").value);
    const bins = Number(document.getElementById("binsInput").value);
    if (!(threshold > 0 && threshold < 1)) throw new Error("Threshold must lie between 0 and 1.");
    if (!Number.isInteger(bins) || bins < 2 || bins > 20) throw new Error("Calibration bins must be a whole number from 2 to 20.");
    const result = analyse(parseCsv(text), threshold, bins);
    state.result = result;
    render(result);
    status.textContent = "Checks complete for " + result.rows + " rows. Nothing was uploaded.";
  } catch (error) {
    state.result = null;
    status.textContent = "Could not run checks. " + error.message;
  }
}

function downloadResult() {
  const status = document.getElementById("status");
  if (!state.result) {
    status.textContent = "Run checks first, then download the JSON result.";
    return;
  }
  const blob = new Blob([JSON.stringify(state.result, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "forecastproof-result.json";
  link.click();
  URL.revokeObjectURL(url);
}

document.getElementById("sampleButton").addEventListener("click", () => {
  document.getElementById("csvInput").value = syntheticSample(400);
  document.getElementById("status").textContent = "Synthetic sample loaded with fixed seed 42. Now run checks.";
});
document.getElementById("runButton").addEventListener("click", runChecks);
document.getElementById("downloadButton").addEventListener("click", downloadResult);
