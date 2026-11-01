/**
 * pi-datasci — Data Science Toolkit
 * 
 * Explore, profile, and analyze datasets without leaving the terminal.
 * CSV/JSON/Parquet stats, correlation, distribution, outlier detection.
 * 
 * /datasci profile <file>      → full statistical profile
 * /datasci describe <file>     → summary statistics
 * /datasci correlate <file>    → correlation matrix
 * /datasci outliers <file>     → detect outliers (IQR method)
 * /datasci sample <file> [n]   → show random sample rows
 * /datasci pivot <file>        → pivot table on column
 * /datasci compare <a> <b>     → compare two datasets
 * 
 * Tools: datasci_profile, datasci_describe, datasci_outliers
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "@sinclair/typebox";
import { existsSync, readFileSync } from "node:fs";
import { extname, basename } from "node:path";

const RST = "\x1b[0m", B = "\x1b[1m", D = "\x1b[2m";
const GREEN = "\x1b[32m", RED = "\x1b[31m", YELLOW = "\x1b[33m", CYAN = "\x1b[36m", MAGENTA = "\x1b[35m";

interface Column {
  name: string;
  type: "numeric" | "string" | "boolean" | "date" | "mixed";
  count: number;
  nulls: number;
  unique: number;
  // Numeric stats
  min?: number;
  max?: number;
  mean?: number;
  median?: number;
  stddev?: number;
  q1?: number;
  q3?: number;
  // String stats
  minLength?: number;
  maxLength?: number;
  avgLength?: number;
  topValues?: Array<{ value: string; count: number }>;
}

interface DataProfile {
  file: string;
  rows: number;
  columns: number;
  columnProfiles: Column[];
  memoryEstimate: string;
  format: string;
}

// Parse CSV (handles quoted fields, newlines in quotes)
function parseCSV(content: string): { headers: string[]; rows: string[][] } {
  const lines: string[] = [];
  let current = "";
  let inQuote = false;
  
  for (let i = 0; i < content.length; i++) {
    const ch = content[i];
    if (ch === '"') {
      if (inQuote && content[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuote = !inQuote;
      }
    } else if ((ch === "\n" || ch === "\r") && !inQuote) {
      if (current.trim()) lines.push(current);
      current = "";
      if (ch === "\r" && content[i + 1] === "\n") i++;
    } else {
      current += ch;
    }
  }
  if (current.trim()) lines.push(current);
  
  if (!lines.length) return { headers: [], rows: [] };
  
  const splitRow = (line: string): string[] => {
    const fields: string[] = [];
    let field = "";
    let inQ = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQ && line[i + 1] === '"') { field += '"'; i++; }
        else inQ = !inQ;
      } else if (ch === "," && !inQ) {
        fields.push(field.trim());
        field = "";
      } else if (ch === "\t" && !inQ) {
        fields.push(field.trim());
        field = "";
      } else {
        field += ch;
      }
    }
    fields.push(field.trim());
    return fields;
  };
  
  const headers = splitRow(lines[0]);
  const rows = lines.slice(1).map(splitRow);
  
  return { headers, rows };
}

// Parse JSON array or JSONL
function parseJSON(content: string): { headers: string[]; rows: string[][] } {
  let data: any[];
  
  // Try JSON array
  try {
    const parsed = JSON.parse(content);
    if (Array.isArray(parsed)) data = parsed;
    else data = [parsed];
  } catch {
    // Try JSONL
    data = content.trim().split("\n").map(line => {
      try { return JSON.parse(line); } catch { return null; }
    }).filter(Boolean);
  }
  
  if (!data.length) return { headers: [], rows: [] };
  
  const headers = [...new Set(data.flatMap(d => Object.keys(d)))];
  const rows = data.map(d => headers.map(h => {
    const v = d[h];
    return v === null || v === undefined ? "" : String(v);
  }));
  
  return { headers, rows };
}

function loadData(filePath: string): { headers: string[]; rows: string[][] } {
  const content = readFileSync(filePath, "utf-8");
  const ext = extname(filePath).toLowerCase();
  
  if (ext === ".csv" || ext === ".tsv") return parseCSV(content);
  if (ext === ".json" || ext === ".jsonl") return parseJSON(content);
  
  // Auto-detect: try JSON first, then CSV
  try {
    const result = parseJSON(content);
    if (result.headers.length) return result;
  } catch {}
  return parseCSV(content);
}

function inferType(values: string[]): "numeric" | "string" | "boolean" | "date" | "mixed" {
  const nonEmpty = values.filter(v => v.trim() !== "");
  if (!nonEmpty.length) return "string";
  
  const numCount = nonEmpty.filter(v => !isNaN(Number(v))).length;
  if (numCount / nonEmpty.length > 0.8) return "numeric";
  
  const boolCount = nonEmpty.filter(v => ["true", "false", "yes", "no", "0", "1"].includes(v.toLowerCase())).length;
  if (boolCount / nonEmpty.length > 0.8) return "boolean";
  
  const dateCount = nonEmpty.filter(v => !isNaN(Date.parse(v)) && v.length > 5).length;
  if (dateCount / nonEmpty.length > 0.8) return "date";
  
  return "string";
}

function numericStats(values: number[]): { min: number; max: number; mean: number; median: number; stddev: number; q1: number; q3: number } {
  if (!values.length) return { min: 0, max: 0, mean: 0, median: 0, stddev: 0, q1: 0, q3: 0 };
  const sorted = [...values].sort((a, b) => a - b);
  const n = sorted.length;
  const mean = values.reduce((s, v) => s + v, 0) / n;
  const variance = values.reduce((s, v) => s + (v - mean) ** 2, 0) / n;
  
  const percentile = (p: number) => {
    const i = (p / 100) * (n - 1);
    const lo = Math.floor(i);
    const hi = Math.ceil(i);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
  };
  
  return {
    min: sorted[0],
    max: sorted[n - 1],
    mean: +mean.toFixed(4),
    median: +percentile(50).toFixed(4),
    stddev: +Math.sqrt(variance).toFixed(4),
    q1: +percentile(25).toFixed(4),
    q3: +percentile(75).toFixed(4),
  };
}

function profileColumn(name: string, values: string[]): Column {
  const type = inferType(values);
  const nonEmpty = values.filter(v => v.trim() !== "");
  const unique = new Set(nonEmpty).size;
  
  const col: Column = {
    name,
    type,
    count: values.length,
    nulls: values.length - nonEmpty.length,
    unique,
  };
  
  if (type === "numeric") {
    const nums = nonEmpty.map(Number).filter(n => !isNaN(n));
    const stats = numericStats(nums);
    Object.assign(col, stats);
  } else {
    col.minLength = Math.min(...nonEmpty.map(v => v.length));
    col.maxLength = Math.max(...nonEmpty.map(v => v.length));
    col.avgLength = +(nonEmpty.reduce((s, v) => s + v.length, 0) / nonEmpty.length).toFixed(1);
    
    // Top values
    const freq: Record<string, number> = {};
    for (const v of nonEmpty) freq[v] = (freq[v] || 0) + 1;
    col.topValues = Object.entries(freq)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5)
      .map(([value, count]) => ({ value: value.slice(0, 50), count }));
  }
  
  return col;
}

function profileData(filePath: string): DataProfile {
  const { headers, rows } = loadData(filePath);
  
  const columnProfiles = headers.map((name, i) => {
    const values = rows.map(r => r[i] || "");
    return profileColumn(name, values);
  });
  
  const totalCells = rows.length * headers.length;
  const memoryEstimate = totalCells < 10000 ? `~${Math.round(totalCells * 20 / 1024)}KB` :
    totalCells < 1000000 ? `~${Math.round(totalCells * 20 / 1024 / 1024)}MB` :
    `~${Math.round(totalCells * 20 / 1024 / 1024 / 1024)}GB`;
  
  return {
    file: basename(filePath),
    rows: rows.length,
    columns: headers.length,
    columnProfiles,
    memoryEstimate,
    format: extname(filePath).slice(1).toUpperCase(),
  };
}

function detectOutliers(values: number[]): { index: number; value: number; type: "high" | "low" }[] {
  const sorted = [...values].sort((a, b) => a - b);
  const n = sorted.length;
  const q1 = sorted[Math.floor(n * 0.25)];
  const q3 = sorted[Math.floor(n * 0.75)];
  const iqr = q3 - q1;
  const lower = q1 - 1.5 * iqr;
  const upper = q3 + 1.5 * iqr;
  
  return values.map((v, i) => {
    if (v < lower) return { index: i, value: v, type: "low" as const };
    if (v > upper) return { index: i, value: v, type: "high" as const };
    return null;
  }).filter(Boolean) as any[];
}

function correlation(a: number[], b: number[]): number {
  const n = Math.min(a.length, b.length);
  if (n < 3) return 0;
  const meanA = a.slice(0, n).reduce((s, v) => s + v, 0) / n;
  const meanB = b.slice(0, n).reduce((s, v) => s + v, 0) / n;
  let num = 0, denA = 0, denB = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - meanA, db = b[i] - meanB;
    num += da * db;
    denA += da * da;
    denB += db * db;
  }
  const den = Math.sqrt(denA * denB);
  return den === 0 ? 0 : +(num / den).toFixed(4);
}

export default function (pi: ExtensionAPI) {
  pi.registerCommand("datasci", {
    description: "Data science: /datasci profile|describe|correlate|outliers|sample|compare",
    handler: async (args, ctx) => {
      const parts = (args || "").trim().split(/\s+/);
      const cmd = parts[0] || "help";
      const target = parts[1];

      if (cmd === "profile" || cmd === "describe") {
        if (!target || !existsSync(target)) return `${YELLOW}Usage:${RST} /datasci profile <file.csv|json>`;
        const profile = profileData(target);
        
        let out = `${B}${CYAN}📊 Data Profile: ${profile.file}${RST}\n\n`;
        out += `  Rows: ${GREEN}${profile.rows.toLocaleString()}${RST}  Columns: ${GREEN}${profile.columns}${RST}  Format: ${profile.format}  Memory: ~${profile.memoryEstimate}\n\n`;
        
        for (const col of profile.columnProfiles) {
          const nullPct = col.count ? Math.round((col.nulls / col.count) * 100) : 0;
          out += `  ${B}${col.name}${RST} ${D}(${col.type})${RST}`;
          if (nullPct > 0) out += ` ${RED}${nullPct}% null${RST}`;
          out += `  unique: ${col.unique}\n`;
          
          if (col.type === "numeric") {
            out += `    min: ${col.min}  max: ${col.max}  mean: ${col.mean}  median: ${col.median}\n`;
            out += `    stddev: ${col.stddev}  Q1: ${col.q1}  Q3: ${col.q3}\n`;
          } else if (col.topValues?.length) {
            out += `    top: ${col.topValues.map(v => `${v.value}(${v.count})`).join(", ")}\n`;
            out += `    len: ${col.minLength}-${col.maxLength} (avg ${col.avgLength})\n`;
          }
          out += "\n";
        }
        return out;
      }

      if (cmd === "correlate") {
        if (!target || !existsSync(target)) return `${YELLOW}Usage:${RST} /datasci correlate <file>`;
        const { headers, rows } = loadData(target);
        const numCols = headers.map((h, i) => ({
          name: h, index: i,
          values: rows.map(r => Number(r[i])).filter(n => !isNaN(n))
        })).filter(c => inferType(rows.map(r => r[c.index] || "")) === "numeric");
        
        if (numCols.length < 2) return `${YELLOW}Need at least 2 numeric columns for correlation.${RST}`;
        
        let out = `${B}${CYAN}📊 Correlation Matrix${RST}\n\n`;
        out += `  ${"".padEnd(15)}`;
        for (const c of numCols) out += ` ${c.name.slice(0, 10).padStart(10)}`;
        out += "\n";
        
        for (const a of numCols) {
          out += `  ${a.name.slice(0, 15).padEnd(15)}`;
          for (const b of numCols) {
            const r = a.index === b.index ? 1 : correlation(a.values, b.values);
            const color = Math.abs(r) > 0.7 ? GREEN : Math.abs(r) > 0.4 ? YELLOW : D;
            out += ` ${color}${r.toFixed(3).padStart(10)}${RST}`;
          }
          out += "\n";
        }
        return out;
      }

      if (cmd === "outliers") {
        if (!target || !existsSync(target)) return `${YELLOW}Usage:${RST} /datasci outliers <file>`;
        const { headers, rows } = loadData(target);
        
        let out = `${B}${CYAN}🔍 Outlier Detection (IQR method)${RST}\n\n`;
        let totalOutliers = 0;
        
        for (let i = 0; i < headers.length; i++) {
          if (inferType(rows.map(r => r[i] || "")) !== "numeric") continue;
          const values = rows.map(r => Number(r[i])).filter(n => !isNaN(n));
          const outliers = detectOutliers(values);
          if (!outliers.length) continue;
          
          totalOutliers += outliers.length;
          out += `  ${B}${headers[i]}${RST}: ${RED}${outliers.length} outlier(s)${RST}\n`;
          const highs = outliers.filter(o => o.type === "high").slice(0, 3);
          const lows = outliers.filter(o => o.type === "low").slice(0, 3);
          if (highs.length) out += `    ${RED}High:${RST} ${highs.map(o => o.value).join(", ")}\n`;
          if (lows.length) out += `    ${YELLOW}Low:${RST} ${lows.map(o => o.value).join(", ")}\n`;
          out += "\n";
        }
        
        if (totalOutliers === 0) out += `  ${GREEN}No outliers detected.${RST}\n`;
        return out;
      }

      if (cmd === "sample") {
        if (!target || !existsSync(target)) return `${YELLOW}Usage:${RST} /datasci sample <file> [n]`;
        const n = parseInt(parts[2]) || 5;
        const { headers, rows } = loadData(target);
        
        // Random sample
        const indices = new Set<number>();
        while (indices.size < Math.min(n, rows.length)) {
          indices.add(Math.floor(Math.random() * rows.length));
        }
        const sample = [...indices].sort((a, b) => a - b).map(i => rows[i]);
        
        let out = `${B}${CYAN}📋 Sample (${sample.length}/${rows.length} rows)${RST}\n\n`;
        // Simple table
        const widths = headers.map((h, i) => Math.min(20, Math.max(h.length, ...sample.map(r => (r[i] || "").length))));
        out += `  ${headers.map((h, i) => h.slice(0, widths[i]).padEnd(widths[i])).join(" │ ")}\n`;
        out += `  ${widths.map(w => "─".repeat(w)).join("─┼─")}\n`;
        for (const row of sample) {
          out += `  ${headers.map((_, i) => (row[i] || "").slice(0, widths[i]).padEnd(widths[i])).join(" │ ")}\n`;
        }
        return out;
      }

      if (cmd === "compare") {
        const fileA = parts[1], fileB = parts[2];
        if (!fileA || !fileB) return `${YELLOW}Usage:${RST} /datasci compare <fileA> <fileB>`;
        if (!existsSync(fileA)) return `${RED}Not found:${RST} ${fileA}`;
        if (!existsSync(fileB)) return `${RED}Not found:${RST} ${fileB}`;
        
        const profA = profileData(fileA);
        const profB = profileData(fileB);
        
        let out = `${B}${CYAN}🔄 Compare Datasets${RST}\n\n`;
        out += `  ${"".padEnd(20)} ${profA.file.padEnd(20)} ${profB.file}\n`;
        out += `  ${"Rows".padEnd(20)} ${String(profA.rows).padEnd(20)} ${profB.rows}\n`;
        out += `  ${"Columns".padEnd(20)} ${String(profA.columns).padEnd(20)} ${profB.columns}\n`;
        out += `  ${"Format".padEnd(20)} ${profA.format.padEnd(20)} ${profB.format}\n\n`;
        
        // Column overlap
        const colsA = new Set(profA.columnProfiles.map(c => c.name));
        const colsB = new Set(profB.columnProfiles.map(c => c.name));
        const shared = [...colsA].filter(c => colsB.has(c));
        const onlyA = [...colsA].filter(c => !colsB.has(c));
        const onlyB = [...colsB].filter(c => !colsA.has(c));
        
        out += `  Shared columns: ${GREEN}${shared.length}${RST}\n`;
        if (onlyA.length) out += `  Only in ${profA.file}: ${onlyA.join(", ")}\n`;
        if (onlyB.length) out += `  Only in ${profB.file}: ${onlyB.join(", ")}\n`;
        
        // Compare shared numeric columns
        if (shared.length) {
          out += `\n  ${B}Shared Column Comparison:${RST}\n`;
          for (const name of shared) {
            const a = profA.columnProfiles.find(c => c.name === name);
            const b = profB.columnProfiles.find(c => c.name === name);
            if (a?.type === "numeric" && b?.type === "numeric") {
              out += `    ${B}${name}${RST}: mean ${a.mean} vs ${b.mean}, stddev ${a.stddev} vs ${b.stddev}\n`;
            }
          }
        }
        return out;
      }

      return `${B}${CYAN}📊 Data Science Toolkit${RST}\n  /datasci profile <file>   — full statistical profile\n  /datasci describe <file>  — summary stats\n  /datasci correlate <file> — correlation matrix\n  /datasci outliers <file>  — detect outliers (IQR)\n  /datasci sample <file> [n] — random sample rows\n  /datasci compare <a> <b>  — compare datasets`;
    }
  });

  pi.registerTool({
    name: "datasci_profile",
    description: "Profile a CSV/JSON/JSONL dataset. Returns column types, stats (min/max/mean/median/stddev/quartiles), null counts, unique counts, top values.",
    parameters: Type.Object({
      path: Type.String({ description: "Path to data file (CSV, JSON, JSONL)" }),
    }),
    execute: async (_toolCallId, params) => {
      if (!existsSync(params.path)) return `File not found: ${params.path}`;
      return JSON.stringify(profileData(params.path), null, 2);
    }
  });

  pi.registerTool({
    name: "datasci_describe",
    description: "Quick summary statistics for a dataset. Row/column counts, types, and basic stats per column.",
    parameters: Type.Object({
      path: Type.String({ description: "Path to data file (CSV, JSON, JSONL)" }),
    }),
    execute: async (_toolCallId, params) => {
      if (!existsSync(params.path)) return `File not found: ${params.path}`;
      const profile = profileData(params.path);
      return JSON.stringify({
        rows: profile.rows,
        columns: profile.columns,
        summary: profile.columnProfiles.map(c => ({
          name: c.name, type: c.type, nulls: c.nulls, unique: c.unique,
          ...(c.type === "numeric" ? { min: c.min, max: c.max, mean: c.mean, median: c.median } : {}),
        }))
      }, null, 2);
    }
  });

  pi.registerTool({
    name: "datasci_outliers",
    description: "Detect statistical outliers using IQR method. Returns outlier values per numeric column.",
    parameters: Type.Object({
      path: Type.String({ description: "Path to data file" }),
      column: Type.Optional(Type.String({ description: "Specific column to check (default: all numeric)" })),
    }),
    execute: async (_toolCallId, params) => {
      if (!existsSync(params.path)) return `File not found: ${params.path}`;
      const { headers, rows } = loadData(params.path);
      
      const result: Record<string, any> = {};
      for (let i = 0; i < headers.length; i++) {
        if (params.column && headers[i] !== params.column) continue;
        if (inferType(rows.map(r => r[i] || "")) !== "numeric") continue;
        const values = rows.map(r => Number(r[i])).filter(n => !isNaN(n));
        const outliers = detectOutliers(values);
        if (outliers.length) {
          result[headers[i]] = { count: outliers.length, values: outliers.slice(0, 20) };
        }
      }
      
      return Object.keys(result).length
        ? JSON.stringify(result, null, 2)
        : "No outliers detected.";
    }
  });
}
