'use strict';

const fs = require('fs');
const path = require('path');
const vscode = require('vscode');
const { validate, validateSmox, DEFAULT_SETS } = require('./validate');
const { validateFmox } = require('./fvalidate');

// Name of a SourceCluster : inline static const std::string Name = "SceneBuffers";
const NAME_RE = /static\s+(?:inline\s+)?(?:const|constexpr)\s+std::(?:string|string_view)\s+Name\s*=\s*"([A-Za-z_]\w*)"/g;

// export <name> of a .smox file
const EXPORT_RE = /^[ \t]*export[ \t]+([A-Za-z_]\w*)[ \t]*\r?$/gm;

let scanned = new Set();
let allTimer = null;
let scanToken = 0;
let diagnostics;
const timers = new Map();

function config() {
    return vscode.workspace.getConfiguration('mdl');
}

function knownSets() {
    const all = new Set(DEFAULT_SETS);
    for (const s of scanned) all.add(s);
    for (const s of config().get('extraSets', [])) all.add(s);
    return all;
}

// the scan is async and does not block the editor : it reads the C++ files of the workspace and takes the names of SourceClusters
// the globs are relative to the open folder , so the same extension works on any machine
async function scanSets() {
    const token = ++scanToken;
    const globs = config().get('sourceGlobs', ['**/include/**/*.hpp']);
    const found = new Set();

    try {
        for (const uri of await vscode.workspace.findFiles('**/*.smox', '**/{node_modules,build,.git}/**', 1000)) {
            try {
                const text = Buffer.from(await vscode.workspace.fs.readFile(uri)).toString('utf8');
                for (const m of text.matchAll(EXPORT_RE)) found.add(m[1]);
            } catch { /* an unreadable file is not an error */ }
        }

        for (const g of globs) {
            const files = await vscode.workspace.findFiles(g, '**/{node_modules,build,.git}/**', 3000);
            await Promise.all(files.map(async (uri) => {
                try {
                    const bytes = await vscode.workspace.fs.readFile(uri);
                    const text = Buffer.from(bytes).toString('utf8');
                    if (!text.includes('Name')) return;
                    for (const m of text.matchAll(NAME_RE)) found.add(m[1]);
                } catch { /* an unreadable file is not an error */ }
            }));
        }
    } catch { /* no workspace */ }

    if (token !== scanToken) return;   // a newer scan has started
    scanned = found;
    revalidateAll();
}

function toRange(doc, d) {
    const len = doc.lineAt(Math.min(d.line, doc.lineCount - 1)).text.length;
    return new vscode.Range(d.line, Math.min(d.start, len), d.line, Math.max(Math.min(d.end, len), Math.min(d.start, len) + 1));
}

const isSmox = (doc) => doc.fileName.toLowerCase().endsWith('.smox');
const isOurs = (doc) => doc.languageId === 'mdl' || doc.languageId === 'fmox';

// the folder of the project : the closest one above the file with CMakeLists.txt , otherwise the open folder
function projectRoot(doc) {
    let dir = path.dirname(doc.uri.fsPath);
    for (;;) {
        if (fs.existsSync(path.join(dir, 'CMakeLists.txt'))) return dir;
        const up = path.dirname(dir);
        if (up === dir) break;
        dir = up;
    }
    return vscode.workspace.getWorkspaceFolder(doc.uri)?.uri.fsPath || path.dirname(doc.uri.fsPath);
}

const isFile = (p) => { try { return fs.statSync(p).isFile(); } catch { return false; } };
const samePath = (a, b) => (process.platform === 'win32' ? a.toLowerCase() === b.toLowerCase() : a === b);

// the path of an import is counted from the root of the project , the same as in the compiler
function readImport(doc, file) {
    const root = projectRoot(doc);
    const fullPath = path.resolve(root, file);

    // an open file is read from the editor , so the errors change before it is saved
    const opened = vscode.workspace.textDocuments.find((d) => d.uri.scheme === 'file' && samePath(d.uri.fsPath, fullPath));
    if (opened) return { found: true, text: opened.getText(), fullPath };

    if (isFile(fullPath)) {
        try { return { found: true, text: fs.readFileSync(fullPath, 'utf8'), fullPath }; } catch { /* reported as not found */ }
    }

    // a common mistake : the path is written from the build folder , like the paths of the shaders in C++
    const fromBuild = path.resolve(root, 'build', file);
    const hint = isFile(fromBuild) ? path.relative(root, fromBuild).replace(/\\/g, '/') : undefined;
    return { found: false, fullPath, hint };
}

function validateDocument(doc) {
    if (!isOurs(doc)) return;
    const found = doc.languageId === 'fmox' ? validateFmox(doc.getText())
        : isSmox(doc) ? validateSmox(doc.getText()).diags
        : validate(doc.getText(), knownSets(), { readImport: (file) => readImport(doc, file) });
    const diags = found.map((d) => {
        const diag = new vscode.Diagnostic(toRange(doc, d), d.message,
            d.severity === 'warning' ? vscode.DiagnosticSeverity.Warning : vscode.DiagnosticSeverity.Error);
        diag.source = 'MDL';
        return diag;
    });
    diagnostics.set(doc.uri, diags);
}

function scheduleValidate(doc) {
    if (!isOurs(doc)) return;
    const key = doc.uri.toString();
    clearTimeout(timers.get(key));
    timers.set(key, setTimeout(() => { timers.delete(key); validateDocument(doc); }, 250));
}

function revalidateAll() {
    for (const doc of vscode.workspace.textDocuments) validateDocument(doc);
}

// a .smox was changed : every .mox which imports it has to be checked again
function scheduleAll() {
    clearTimeout(allTimer);
    allTimer = setTimeout(revalidateAll, 250);
}

function activate(context) {
    diagnostics = vscode.languages.createDiagnosticCollection('mdl');
    context.subscriptions.push(diagnostics);

    // a file was created , deleted or changed outside of the editor
    const watcher = vscode.workspace.createFileSystemWatcher('**/*.smox');
    context.subscriptions.push(
        watcher,
        watcher.onDidCreate(() => { scheduleAll(); scanSets(); }),
        watcher.onDidDelete(() => { scheduleAll(); scanSets(); }),
        watcher.onDidChange(() => { scheduleAll(); scanSets(); }),
    );

    context.subscriptions.push(
        vscode.workspace.onDidOpenTextDocument(validateDocument),
        vscode.workspace.onDidChangeTextDocument((e) => {
            scheduleValidate(e.document);
            if (isSmox(e.document)) scheduleAll();
        }),
        vscode.workspace.onDidCloseTextDocument((doc) => {
            diagnostics.delete(doc.uri);
            if (isSmox(doc)) scheduleAll();
        }),
        vscode.workspace.onDidChangeConfiguration((e) => {
            if (e.affectsConfiguration('mdl')) { scanSets(); }
        }),
        vscode.workspace.onDidSaveTextDocument((doc) => {
            // a new SourceCluster was written : the names have to be scanned again
            if (doc.fileName.endsWith('.hpp')) scanSets();
        }),
        vscode.commands.registerCommand('mdl.rescanSets', async () => {
            await scanSets();
            vscode.window.showInformationMessage(`MDL : ${knownSets().size} sets are known`);
        }),
    );

    revalidateAll();
    scanSets();   // async , the first validation uses the default list and is repeated when the scan ends
}

function deactivate() {
    clearTimeout(allTimer);
    for (const t of timers.values()) clearTimeout(t);
}

module.exports = { activate, deactivate };
