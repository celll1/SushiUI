#!/usr/bin/env node
"use strict";

// Computes a deterministic SHA-256 fingerprint of all frontend build inputs so
// start.bat only runs `npm run build` when frontend sources/config changed.
const crypto = require("crypto");
const fs = require("fs");
const path = require("path");

const FRONTEND_DIR = path.resolve(__dirname, "..");
const STATIC_FILES = [
  "package.json",
  "package-lock.json",
  "next.config.js",
  "next.config.mjs",
  "tsconfig.json",
  "tailwind.config.js",
  "tailwind.config.ts",
  "postcss.config.js",
  "postcss.config.mjs",
  ".env",
  ".env.local",
  ".env.production",
  ".env.production.local",
  path.join("..", "backend", ".port_info"),
];
const SOURCE_DIRS = ["src", "public"];

function collectFiles(rootDir, relDir, out) {
  const absDir = path.join(rootDir, relDir);
  if (!fs.existsSync(absDir)) return;
  const entries = fs.readdirSync(absDir, { withFileTypes: true });
  entries.sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    if (entry.name === ".DS_Store") continue;
    const rel = path.join(relDir, entry.name);
    if (entry.isDirectory()) {
      collectFiles(rootDir, rel, out);
    } else if (entry.isFile()) {
      out.push(rel);
    }
  }
}

function computeFingerprint(frontendDir = FRONTEND_DIR) {
  const hash = crypto.createHash("sha256");
  const files = [];

  for (const rel of STATIC_FILES) {
    const abs = path.resolve(frontendDir, rel);
    if (fs.existsSync(abs) && fs.statSync(abs).isFile()) {
      files.push({ key: rel.replace(/\\/g, "/"), abs });
    }
  }
  for (const dir of SOURCE_DIRS) {
    const rels = [];
    collectFiles(frontendDir, dir, rels);
    for (const rel of rels) {
      files.push({ key: rel.replace(/\\/g, "/"), abs: path.join(frontendDir, rel) });
    }
  }

  for (const file of files) {
    hash.update(file.key);
    hash.update("\0");
    hash.update(fs.readFileSync(file.abs));
    hash.update("\0");
  }
  return hash.digest("hex");
}

function stampPath(frontendDir = FRONTEND_DIR) {
  return path.join(frontendDir, ".next", ".build_fingerprint");
}

function checkBuildFresh(frontendDir = FRONTEND_DIR) {
  const buildIdPath = path.join(frontendDir, ".next", "BUILD_ID");
  if (!fs.existsSync(buildIdPath)) {
    return { fresh: false, reason: "no production build found (.next/BUILD_ID missing)" };
  }
  const stamp = stampPath(frontendDir);
  if (!fs.existsSync(stamp)) {
    return { fresh: false, reason: "missing build fingerprint" };
  }
  const stored = fs.readFileSync(stamp, "utf8").trim();
  const current = computeFingerprint(frontendDir);
  if (stored !== current) {
    return { fresh: false, reason: "frontend source or configuration changed" };
  }
  return { fresh: true, fingerprint: current };
}

function writeStamp(frontendDir = FRONTEND_DIR) {
  const nextDir = path.join(frontendDir, ".next");
  if (!fs.existsSync(nextDir)) {
    throw new Error(".next directory does not exist; run npm run build first");
  }
  const current = computeFingerprint(frontendDir);
  fs.writeFileSync(stampPath(frontendDir), `${current}\n`, "utf8");
  return current;
}

if (require.main === module) {
  const cmd = process.argv[2] || "check";
  if (cmd === "check") {
    const result = checkBuildFresh();
    if (result.fresh) {
      console.log("[INFO] Production frontend build is up to date");
      process.exit(0);
    }
    console.log(`[INFO] Frontend rebuild required (${result.reason})`);
    process.exit(1);
  } else if (cmd === "write") {
    const digest = writeStamp();
    console.log(`[INFO] Saved frontend build fingerprint (${digest.slice(0, 12)})`);
    process.exit(0);
  } else if (cmd === "print") {
    console.log(computeFingerprint());
    process.exit(0);
  } else {
    console.error(`Usage: node build-fingerprint.cjs [check|write|print]`);
    process.exit(2);
  }
}

module.exports = { computeFingerprint, checkBuildFresh, writeStamp };
