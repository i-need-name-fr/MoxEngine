// the extension itself : the documents of vscode -> mox-hlsl-server -> the errors , the completion , the hover ...
"use strict";
const vscode = require("vscode");
const path = require("path");
const fs = require("fs");
const c = require("./client");
const I = require("./intrinsics");

const HEADERS = new Set([".hlsl", ".hlsli", ".h", ".fx", ".fxh", ".inc", ".ush", ".usf"]);
const key = (f) => path.normalize(f).replace(/\\/g, "/").toLowerCase();
const isShader = (d) => d && d.languageId === "hlsl" && d.uri.scheme === "file";
const isSource = (d) => d && d.uri.scheme === "file" && (d.languageId === "hlsl" || HEADERS.has(path.extname(d.uri.fsPath).toLowerCase()));
const setting = (n) => vscode.workspace.getConfiguration("mox-hlsl").get(n);

class Engine {
    constructor(context) {
        this.context = context;
        this.out = vscode.window.createOutputChannel("Mox HLSL");
        this.diagnostics = vscode.languages.createDiagnosticCollection("mox-hlsl");
        this.status = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 90);
        this.status.command = "mox-hlsl.chooseContext";
        this.inactive = vscode.window.createTextEditorDecorationType({ opacity: "0.5", isWholeLine: true });
        this.states = new Map();        // the key of a shader -> what is known about it
        this.chosen = new Map(Object.entries(context.workspaceState.get("contexts", {})));
        this.contexts = new Map();      // the key of a file -> the shader that it is checked through
        this.queue = [];
        this.running = null;
        this.root = undefined;
        this.published = new Set();
        this.lastEntry = null;
        this.roots = new Map();         // a folder -> its project
        this.configuring = null;
    }

    log(m) { this.out.appendLine(`${new Date().toLocaleTimeString()}  ${m}`); }

    // the servers are started for the engine of the file , another engine ( another folder ) configures them again
    async use(file) {
        const open = vscode.workspace.getWorkspaceFolder(vscode.Uri.file(file));
        const dir = path.dirname(file);
        if (!this.roots.has(dir)) this.roots.set(dir, c.projectRoot(file, open && open.uri.fsPath));
        const root = this.roots.get(dir);
        if (this.configuring && root === this.root) return this.configuring;
        this.root = root;
        this.configuring = this.configure(root);
        return this.configuring;
    }

    async configure(root) {
        this.stopServers();
        this.contexts.clear();
        this.dll = c.findCompiler(setting("dxcompiler"));
        if (!this.dll) {
            vscode.window.showErrorMessage("Mox HLSL : dxcompiler.dll is not found . Install the Vulkan SDK or set mox-hlsl.dxcompiler .");
            return false;
        }
        const own = setting("flags") || [];
        const engine = c.engineFlags(root);
        this.isEngine = !!engine;
        this.flags = own.length ? own.slice() : engine || c.DEFAULT_FLAGS.slice();
        const extra = (setting("includeDirs") || []).map((d) => path.resolve(root, d));
        this.includeDirs = [...c.includeFolders(root, this.isEngine), ...extra].map((d) => d.replace(/\\/g, "/"));
        const header = engine ? path.join(root, "include", "shaderStructures", "shaderStructure.h") : "";
        this.sense = new c.Server(this.dll, (m) => this.log("sense : " + m));
        this.builder = new c.Server(this.dll, (m) => this.log("compiler : " + m));
        for (const s of [this.sense, this.builder]) s.configure(this.includeDirs, c.senseFlags(this.flags), header && c.exists(header) ? header : "", root.replace(/\\/g, "/"));
        for (const d of vscode.workspace.textDocuments) if (d.isDirty && isSource(d)) this.overlay(d);
        this.log(`project ${root} , ${this.dll}`);
        this.log("include folders : " + this.includeDirs.join(" ; "));
        if (setting("nativeDescriptorHeap")) {
            if (await this.builder.request("knows", "-fspv-use-descriptor-heap")) {
                this.flags.push("-fspv-use-descriptor-heap", "-fspv-extension=SPV_EXT_descriptor_heap");
            } else vscode.window.showWarningMessage("Mox HLSL : this DXC does not know -fspv-use-descriptor-heap . A newer one is needed for VK_EXT_descriptor_heap ( mox-hlsl.dxcompiler ) .");
        }
        this.log("flags : " + this.flags.join(" "));
        return true;
    }

    stopServers() {
        for (const s of [this.sense, this.builder]) if (s) s.dispose();
        this.sense = this.builder = null;
        this.running = null;
        this.queue = [];
    }

    overlay(d) { for (const s of [this.sense, this.builder]) if (s) s.overlay(d.uri.fsPath, d.getText()); }
    closeOverlay(d) { for (const s of [this.sense, this.builder]) if (s) s.close(d.uri.fsPath); }

    // ---------------------------------------------------------------- the shader that a file is checked through

    async contextOf(file) {
        if (!(await this.use(file))) return null;
        const k = key(file);
        if (await this.sense.request("entry", file)) { this.lastEntry = file; return file; }
        const found = this.contexts.get(k);
        if (found) return found;
        const list = await this.includers(file);
        const chosen = this.chosen.get(k);
        let r = list.find((x) => chosen && key(x) === key(chosen));
        // the shader that was open last , then any open one , then the first
        if (!r) r = list.find((x) => this.lastEntry && key(x) === key(this.lastEntry));
        if (!r) r = list.find((x) => vscode.workspace.textDocuments.some((d) => key(d.uri.fsPath) === key(x)));
        r = r || list[0] || file;
        this.contexts.set(k, r);
        return r;
    }

    async includers(file) {
        return (await this.sense.request("includers", file, this.root)) || [];
    }

    async choose() {
        const e = vscode.window.activeTextEditor;
        if (!e || !isShader(e.document)) return;
        const file = e.document.uri.fsPath;
        const list = await this.includers(file);
        if (!list.length) { vscode.window.showInformationMessage("Mox HLSL : the file is checked by itself , no shader includes it ."); return; }
        const pick = await vscode.window.showQuickPick(list.map((x) => ({ label: path.basename(x), description: this.root ? path.relative(this.root, x) : x, file: x })), { placeHolder: "Check this file through the shader" });
        if (!pick) return;
        this.chosen.set(key(file), pick.file);
        this.contexts.set(key(file), pick.file);
        this.context.workspaceState.update("contexts", Object.fromEntries(this.chosen));
        this.check(e.document, 0);
    }

    // ---------------------------------------------------------------- the errors

    state(root) {
        const k = key(root);
        if (!this.states.has(k)) this.states.set(k, { root, version: 0, live: null, full: null, falses: new Set(), only: [], files: new Set([k]), skipped: [] });
        return this.states.get(k);
    }

    // the document is shown or changed
    async check(doc, delay) {
        const file = doc.uri.fsPath;
        const root = await this.contextOf(file);
        if (!root) return;
        this.schedule(this.state(root), delay);
        this.showStatus();
    }

    // a file has changed : every open shader that contains it is checked again , also when the file is a header
    changed(file) {
        const k = key(file);
        for (const s of this.states.values()) if (s.files.has(k)) this.schedule(s, setting("delay"));
    }

    schedule(s, delay) {
        s.version++;
        clearTimeout(s.liveTimer);
        clearTimeout(s.fullTimer);
        s.liveTimer = setTimeout(() => this.runLive(s), Math.min(delay, 100));
        if (setting("compile") === "onType" || !delay) s.fullTimer = setTimeout(() => this.enqueue(s), delay);
    }

    async runLive(s) {
        if (!this.sense) return;
        const version = s.version;
        const r = await this.sense.request("live", s.root);
        if (!r || version !== s.version) return;
        s.live = r.diags;
        s.files = new Set(r.files.map(key).concat(key(s.root)));
        s.skipped = r.skipped;
        // the compiler of the engine has only its own folders : what only the search has found breaks there
        s.far = (setting("includeWarning") ? r.far : []).filter((x) => !r.skipped.some((k) => k.file === x.file && x.line >= k.start && x.line <= k.end));
        s.liveVersion = version;
        this.publish();
        this.decorate();
        this.hintsChanged.fire();
    }

    enqueue(s) {
        // the compilation of the old text is not needed , probeRT takes seconds
        if (this.running && this.running.s === s) { this.running.stale = true; this.builder.kill(); }
        this.queue = this.queue.filter((x) => x !== s);
        this.queue.unshift(s);
        this.pump();
    }

    async pump() {
        if (this.running || !this.queue.length || !this.builder) return;
        const s = this.queue.shift();
        const job = (this.running = { s, version: s.version, stale: false });
        this.showStatus();
        const start = Date.now();
        const r = await this.builder.request("compile", s.root, this.flags.join("\n"));
        if (this.running === job) this.running = null;
        if (r && !job.stale && job.version === s.version) {
            s.full = r.diags;
            s.fullVersion = s.version;
            s.ms = Date.now() - start;
            s.ok = r.ok;
            s.failed = false;
            // the fast check has no SPIR-V mode : what it alone calls an error is wrong and is hidden from now on
            const real = new Set(r.diags.filter((d) => d.severity > 2).map((d) => key(d.file) + d.line));
            const fast = new Set((s.live || []).map((d) => key(d.file) + d.line));
            if (s.liveVersion === s.version) {
                s.falses = new Set(s.live.filter((d) => !real.has(key(d.file) + d.line)).map((d) => key(d.file) + d.message));
                s.only = r.diags.filter((d) => d.severity > 2 && !fast.has(key(d.file) + d.line));
            }
            this.publish();
        } else if (!r && !job.stale) {
            s.failed = true;
            this.log(`the compiler has died on ${s.root}`);
        }
        this.showStatus();
        this.pump();
    }

    shown(s) {
        if (s.full && s.fullVersion === s.version) return s.full;
        const live = (s.live || []).filter((d) => !s.falses.has(key(d.file) + d.message) && !/vector initialization \(expected \d{5,}/.test(d.message));
        return live.concat(s.only);
    }

    publish() {
        const files = new Map();
        const seen = new Set();
        const warnings = setting("warnings");
        for (const s of this.states.values()) {
            for (const f of s.far || []) {
                const id = key(f.file) + f.line + f.name;
                if (seen.has(id)) continue;
                seen.add(id);
                const good = relative(f.file, f.path);
                const x = new vscode.Diagnostic(this.lineRange(f), `found by the search : ${good} . ${this.isEngine ? "The engine will not find it" : "A compiler needs the folder or this path"}`, this.isEngine ? vscode.DiagnosticSeverity.Warning : vscode.DiagnosticSeverity.Information);
                x.source = "mox-hlsl";
                x.code = "include";
                if (!files.has(key(f.file))) files.set(key(f.file), [vscode.Uri.file(f.file), []]);
                files.get(key(f.file))[1].push(x);
            }
            let last = null;
            for (const d of this.shown(s)) {
                const uri = vscode.Uri.file(d.file);
                if (d.severity === 1) {
                    if (last) last.relatedInformation = (last.relatedInformation || []).concat(new vscode.DiagnosticRelatedInformation(new vscode.Location(uri, new vscode.Position(d.line, d.col)), d.message));
                    continue;
                }
                last = null;
                if (d.severity === 2 && !warnings) continue;
                const id = key(d.file) + d.line + d.message;
                if (seen.has(id)) continue;
                seen.add(id);
                const x = new vscode.Diagnostic(this.wordRange(d), d.message, d.severity > 2 ? vscode.DiagnosticSeverity.Error : vscode.DiagnosticSeverity.Warning);
                x.source = "dxc";
                if (key(d.file) !== key(s.root)) x.source = `dxc , ${path.basename(s.root)}`;
                last = x;
                if (!files.has(key(d.file))) files.set(key(d.file), [uri, []]);
                files.get(key(d.file))[1].push(x);
            }
        }
        for (const u of this.published) if (!files.has(key(u.fsPath))) this.diagnostics.delete(u);
        this.published = new Set();
        for (const [uri, list] of files.values()) { this.diagnostics.set(uri, list); this.published.add(uri); }
        this.showStatus();
    }

    // the name inside of the quotes of an #include
    lineRange(f) {
        const doc = vscode.workspace.textDocuments.find((x) => key(x.uri.fsPath) === key(f.file));
        const t = doc && f.line < doc.lineCount ? doc.lineAt(f.line).text : "";
        const a = Math.max(t.indexOf(f.name), 0);
        return new vscode.Range(f.line, a, f.line, a + f.name.length);
    }

    wordRange(d) {
        const doc = vscode.workspace.textDocuments.find((x) => key(x.uri.fsPath) === key(d.file));
        const p = new vscode.Position(d.line, d.col);
        if (doc && d.line < doc.lineCount) {
            const w = doc.getWordRangeAtPosition(p);
            if (w) return w;
            const t = doc.lineAt(d.line);
            if (d.col >= t.text.length) return new vscode.Range(d.line, t.firstNonWhitespaceCharacterIndex, d.line, Math.max(t.text.length, 1));
        }
        return new vscode.Range(p, p.translate(0, 1));
    }

    decorate() {
        for (const e of vscode.window.visibleTextEditors) {
            if (!isShader(e.document)) continue;
            const k = key(e.document.uri.fsPath);
            const root = this.contexts.get(k) || e.document.uri.fsPath;
            const s = this.states.get(key(root));
            const list = s && setting("inactiveRegions") ? s.skipped.filter((x) => key(x.file) === k) : [];
            e.setDecorations(this.inactive, list.map((x) => new vscode.Range(x.start, 0, Math.min(x.end, e.document.lineCount - 1), 0)));
        }
    }

    showStatus() {
        const e = vscode.window.activeTextEditor;
        if (!e || !isShader(e.document)) { this.status.hide(); return; }
        const file = e.document.uri.fsPath;
        const root = this.contexts.get(key(file)) || file;
        const s = this.states.get(key(root));
        const through = key(root) === key(file) ? "" : ` via ${path.basename(path.dirname(root))}/${path.basename(root)}`;
        const errors = s ? this.shown(s).filter((d) => d.severity > 2).length : 0;
        const busy = s && ((this.running && this.running.s === s) || this.queue.includes(s));
        this.status.text = `${busy ? "$(sync~spin)" : s && s.failed ? "$(warning)" : errors ? `$(error) ${errors}` : "$(check)"} HLSL${through}`;
        this.status.tooltip = s && s.failed ? "the compiler has died on this shader , see the output Mox HLSL" : s && s.ms ? `the last full compilation : ${s.ms} ms\nclick : the shader that this file is checked through` : "click : the shader that this file is checked through";
        this.status.show();
    }

    // a shader that no open document needs any more
    async forget() {
        const used = new Set();
        for (const d of vscode.workspace.textDocuments) if (isShader(d)) { const r = this.contexts.get(key(d.uri.fsPath)) || d.uri.fsPath; used.add(key(r)); }
        for (const [k, s] of this.states) {
            if (used.has(k)) continue;
            clearTimeout(s.liveTimer);
            clearTimeout(s.fullTimer);
            this.queue = this.queue.filter((x) => x !== s);
            this.states.delete(k);
        }
        this.publish();
    }

    // the request about a place of a document
    async ask(cmd, doc, pos, ...more) {
        const root = await this.contextOf(doc.uri.fsPath);
        if (!root) return null;
        return this.sense.request(cmd, root, doc.uri.fsPath, pos.line, pos.character, ...more);
    }

    async resolveInclude(file, name) {
        await this.use(file);
        return this.sense ? this.sense.request("resolve", file, name) : null;
    }
}

// ---------------------------------------------------------------- the text around the cursor

// the path from a file to another one , as it is written in an #include
function relative(from, to) { return path.relative(path.dirname(from), to).replace(/\\/g, "/"); }

// is the end of the line in a // comment or in a string
function inComment(text) {
    let s = false;
    for (let i = 0; i < text.length; i++) {
        if (s) { if (text[i] === "\\") i++; else if (text[i] === '"') s = false; continue; }
        if (text[i] === '"') s = true;
        else if (text[i] === "/" && text[i + 1] === "/") return true;
    }
    return s;
}

const INCLUDE = /^\s*#\s*include\s*["<]([^">]*)/;

// the calls that the cursor is inside of , the inner one is the first : the place of the name , the number of the argument
function callsAt(doc, pos) {
    const calls = [];
    let depth = 0, arg = 0;
    for (let l = pos.line; l >= 0 && l > pos.line - 40; l--) {
        let t = doc.lineAt(l).text;
        if (l === pos.line) t = t.slice(0, pos.character);
        const cut = t.indexOf("//");
        if (cut >= 0) t = t.slice(0, cut);
        for (let i = t.length - 1; i >= 0; i--) {
            const ch = t[i];
            if (ch === ")" || ch === "]" || ch === "}") depth++;
            else if (ch === "[") { if (depth === 0) arg = 0; else depth--; }
            else if (ch === "(") {
                if (depth > 0) { depth--; continue; }
                // name( and name<T , 4>(
                const m = /([A-Za-z_]\w*)\s*(?:<[^<>()]*(?:<[^<>()]*>[^<>()]*)*>)?\s*$/.exec(t.slice(0, i));
                if (m && ["if", "for", "while", "switch", "return"].includes(m[1])) return calls;
                // a bracket without a name only groups : the call is further outside
                if (m) calls.push({ name: m[1], pos: new vscode.Position(l, m.index), arg });
                arg = 0;
            } else if (ch === "," && depth === 0) arg++;
            else if ((ch === ";" || ch === "{") && depth === 0) return calls;
            else if (ch === "{") depth--;
        }
    }
    return calls;
}

// TraceRayInline<class TResult>(TRay Ray) const -> TraceRayInline(Ray) : the template parameters of the objects of DXC say nothing
function cleanSig(s) {
    if (!/<class /.test(s)) return s;
    return s.replace(/<class [^>]*>/, "").replace(/\bT[A-Z]\w*(<[^>]*>)? (?=\w)/g, "").replace(/\) const$/, ")");
}
const cleanType = (t) => (t === "TResult" ? "" : t.replace(/ &__restrict/g, ""));

const K = vscode.CompletionItemKind;
const KINDS = { 2: K.Struct, 4: K.Class, 5: K.Enum, 6: K.Field, 7: K.EnumMember, 8: K.Function, 9: K.Variable, 10: K.Variable, 20: K.TypeParameter, 21: K.Method, 22: K.Module, 30: K.Function, 31: K.Class, 36: K.TypeParameter, 501: K.Constant };
const S = vscode.SymbolKind;
const SYMBOLS = { 2: S.Struct, 4: S.Class, 5: S.Enum, 6: S.Field, 7: S.EnumMember, 8: S.Function, 9: S.Variable, 20: S.TypeParameter, 21: S.Method, 22: S.Namespace, 30: S.Function, 31: S.Class, 36: S.TypeParameter };

function activate(context) {
    const g = new Engine(context);
    g.hintsChanged = new vscode.EventEmitter();
    const on = (...d) => context.subscriptions.push(...d);
    on(g.out, g.diagnostics, g.status, g.inactive, g.hintsChanged, { dispose: () => g.stopServers() });
    const hlsl = { language: "hlsl", scheme: "file" };

    // ---------------------------------------------------------------- the documents

    on(vscode.workspace.onDidOpenTextDocument((d) => { if (isShader(d)) g.check(d, 0); }));
    on(vscode.workspace.onDidChangeTextDocument((e) => {
        if (!isSource(e.document) || !e.contentChanges.length) return;
        if (!g.sense) return;
        g.overlay(e.document);
        g.changed(e.document.uri.fsPath);
    }));
    on(vscode.workspace.onDidSaveTextDocument((d) => {
        if (!isSource(d) || !g.sense) return;
        g.closeOverlay(d);
        for (const s of g.states.values()) if (s.files.has(key(d.uri.fsPath)) && setting("compile") === "onSave") g.enqueue(s);
        if (/DXCManager\.hpp$/i.test(d.uri.fsPath)) restart();
    }));
    on(vscode.workspace.onDidCloseTextDocument((d) => {
        if (!isSource(d) || !g.sense) return;
        g.closeOverlay(d);
        if (d.isDirty) g.changed(d.uri.fsPath);
        g.contexts.delete(key(d.uri.fsPath));
        g.forget();
    }));
    // a header changed outside of the editor : git , another program
    const watch = vscode.workspace.createFileSystemWatcher("**/*.{hlsl,hlsli,h,fx,fxh,inc,ush,usf}");
    const disk = (u) => {
        if (vscode.workspace.textDocuments.some((d) => d.isDirty && key(d.uri.fsPath) === key(u.fsPath))) return;
        g.changed(u.fsPath);
    };
    on(watch, watch.onDidChange(disk), watch.onDidCreate((u) => { for (const s of g.states.values()) g.schedule(s, setting("delay")); disk(u); }), watch.onDidDelete(disk));
    on(vscode.window.onDidChangeActiveTextEditor((e) => {
        if (e && isShader(e.document)) g.check(e.document, 0); else g.showStatus();
        g.decorate();
    }));
    on(vscode.window.onDidChangeVisibleTextEditors(() => g.decorate()));

    const restart = async () => {
        g.configuring = null;
        g.states.clear();
        for (const d of vscode.workspace.textDocuments) if (isShader(d)) await g.check(d, 0);
    };
    on(vscode.workspace.onDidChangeConfiguration((e) => { if (e.affectsConfiguration("mox-hlsl")) restart(); }));

    on(vscode.commands.registerCommand("mox-hlsl.restart", restart));
    on(vscode.commands.registerCommand("mox-hlsl.chooseContext", () => g.choose()));
    on(vscode.commands.registerCommand("mox-hlsl.showFlat", async () => {
        const e = vscode.window.activeTextEditor;
        if (!e || !isShader(e.document)) return;
        const root = await g.contextOf(e.document.uri.fsPath);
        const text = root && (await g.sense.request("flat", root));
        if (text) vscode.window.showTextDocument(await vscode.workspace.openTextDocument({ language: "hlsl", content: text }), { preview: true });
    }));

    // ---------------------------------------------------------------- the completion

    on(vscode.languages.registerCompletionItemProvider(hlsl, {
        async provideCompletionItems(doc, pos) {
            const line = doc.lineAt(pos.line).text;
            const before = line.slice(0, pos.character);
            const list = (names, kind, detail) => names.map((n) => { const x = new vscode.CompletionItem(n, kind); if (detail) x.detail = detail; return x; });

            const inc = INCLUDE.exec(before);
            if (inc && !/["<][^">]*[">]/.test(before)) {
                await g.use(doc.uri.fsPath);
                const part = inc[1].slice(0, inc[1].lastIndexOf("/") + 1);
                const seen = new Map();
                for (const d of [path.dirname(doc.uri.fsPath), ...(g.includeDirs || [])]) {
                    let files = [];
                    try { files = fs.readdirSync(path.resolve(d, part), { withFileTypes: true }); } catch { continue; }
                    for (const f of files) {
                        if (f.isDirectory()) seen.set(f.name, K.Folder);
                        else if (HEADERS.has(path.extname(f.name).toLowerCase())) seen.set(f.name, K.File);
                    }
                }
                if (!part) seen.set("..", K.Folder);
                // a file of the project by its name alone : the right path is written for it
                const all = part ? [] : (await g.sense.request("files")) || [];
                const me = key(doc.uri.fsPath);
                const named = all.filter((f) => key(f) !== me).map((f) => {
                    const rel = relative(doc.uri.fsPath, f);
                    const x = new vscode.CompletionItem({ label: path.basename(f), description: rel }, K.Reference);
                    x.insertText = rel;
                    x.filterText = path.basename(f);
                    x.sortText = "z" + rel.length.toString().padStart(4, "0") + rel;
                    x.range = new vscode.Range(pos.line, pos.character - inc[1].length, pos.line, pos.character);
                    return x;
                });
                return named.concat([...seen].map(([n, kind]) => {
                    const x = new vscode.CompletionItem(n, kind);
                    if (kind === K.Folder) { x.insertText = n + "/"; x.command = { command: "editor.action.triggerSuggest", title: "" }; }
                    return x;
                }));
            }
            if (/\[\s*shader\s*\(\s*"\w*$/.test(before)) return list(I.STAGES, K.EnumMember);
            if (inComment(before)) return null;
            if (/\[\[\s*vk::\w*$/.test(before)) {
                return I.VK.map((v) => { const x = new vscode.CompletionItem(v.replace(/\(.*/, ""), K.Property); x.detail = "vk::" + v; x.insertText = v; return x; });
            }
            const word = /\w*$/.exec(before)[0];
            const head = before.slice(0, before.length - word.length).trimEnd();
            if (/^\d/.test(word)) return null;
            const member = head.endsWith(".") && !/(^|[^\w\])])\d+\.$/.test(head);
            const scope = head.endsWith("::");
            if (head.endsWith(".") && !member) return null;
            if (!member && !scope && /[^:?]:$/.test(head) && !/\?|\bcase\b|\bdefault\b/.test(head) && !/^\s*(public|private)/.test(head)) return list(I.SEMANTICS, K.Constant, "semantic");
            if (head.endsWith(":") && !scope && !/\?/.test(head)) return null;

            const r = await g.ask("complete", doc, pos);
            const found = new Map();
            for (const i of r ? r.items : []) {
                if (member && (i.kind === 2 || i.kind === 4 || i.kind === 31)) continue;
                if (found.has(i.name)) { found.get(i.name).more++; continue; }
                found.set(i.name, { i, more: 0 });
            }
            const callNext = /^\s*[(<]/.test(line.slice(pos.character));
            const make = (name, kind, type, sig, doc2) => {
                const x = new vscode.CompletionItem({ label: name, detail: sig ? sig.slice(name.length).trim() : undefined, description: type || undefined }, kind);
                if (doc2) x.documentation = doc2;
                if (sig && sig.includes("(") && !callNext) {
                    x.insertText = new vscode.SnippetString(/\(\s*\)/.test(sig) ? `${name}()` : `${name}($0)`);
                    x.command = { command: "editor.action.triggerParameterHints", title: "" };
                }
                return x;
            };
            const items = [];
            for (const [name, { i, more }] of found) {
                const sig = i.sig || "";
                const x = make(name, KINDS[i.kind] || K.Text, cleanType(i.type), sig.includes("(") && i.kind !== 501 ? cleanSig(sig) : "");
                if (more) x.documentation = `+ ${more} overload${more > 1 ? "s" : ""}`;
                // the names of the engine before the names of HLSL and the macros
                x.sortText = (i.kind === 501 ? "3" : "1") + name;
                items.push(x);
            }
            if (!member && !scope) {
                for (const f of I.table.values()) if (!found.has(f.name)) { const x = make(f.name, K.Function, f.type, f.sigs[0], f.doc); x.sortText = "2" + f.name; items.push(x); }
                for (const [n, kind] of [...I.TYPES.map((t) => [t, K.Struct]), ...I.KEYWORDS.map((t) => [t, K.Keyword])]) if (!found.has(n)) { const x = new vscode.CompletionItem(n, kind); x.sortText = "2" + n; items.push(x); }
                for (const n of ["ResourceDescriptorHeap", "SamplerDescriptorHeap"]) { const x = new vscode.CompletionItem(n, K.Variable); x.detail = "the bindless heap : " + n + "[index]"; x.insertText = new vscode.SnippetString(n + "[$0]"); x.sortText = "2" + n; items.push(x); }
            }
            return items;
        },
    }, ".", ":", "/", '"'));

    // ---------------------------------------------------------------- the signatures

    const signaturesOf = async (doc, call) => {
        const count = (s) => I.params(s).length;
        const own = (await g.ask("signatures", doc, call.pos, call.name)) || [];
        const f = own.length ? null : I.table.get(call.name);
        if (f) return f.sigs.map((s) => [f.type, s, f.doc]);
        const before = doc.lineAt(call.pos.line).text.slice(0, call.pos.character);
        // the compiler shows out and inout as a reference , the source has the real words
        if (own.length && !own.some((i) => i.sig.includes("&"))) return own.map((i) => [cleanType(i.type), cleanSig(i.sig), ""]);
        if (!own.length && (I.TYPES.includes(call.name) || /^(float|int|uint|bool|half)\d?(x\d)?$/.test(call.name))) return [];
        const written = (await g.sense.request("declared", await g.contextOf(doc.uri.fsPath), call.name)) || [];
        if (own.length) return own.map((i) => {
            const same = i.sig.includes("&") ? written.filter((w) => count(w.sig) === count(i.sig)) : [];
            return [cleanType(i.type), same.length === 1 ? same[0].sig : cleanSig(i.sig).replace(/(\w+) &(?:__restrict )?/g, "inout $1 "), ""];
        });
        // a variable of the type Name name(...) is not a call
        if (/[\w>]\s+$/.test(before) && !/\b(return|else|case)\s+$/.test(before)) return [];
        return written.map((w) => [w.type, w.sig, w.included ? "" : `not included here : ${path.basename(w.file)}:${w.line + 1}`]);
    };

    on(vscode.languages.registerSignatureHelpProvider(hlsl, {
        async provideSignatureHelp(doc, pos) {
            if (inComment(doc.lineAt(pos.line).text.slice(0, pos.character))) return null;
            // float3( inside of the arguments of a call has nothing to say : the call around it is shown then
            let call, sigs = [];
            for (call of callsAt(doc, pos).slice(0, 4)) {
                sigs = await signaturesOf(doc, call);
                if (sigs.length) break;
            }
            if (!sigs.length) return null;
            const h = new vscode.SignatureHelp();
            for (const [type, sig, text] of sigs) {
                const head = type ? type + " " : "";
                const x = new vscode.SignatureInformation(head + sig, text);
                x.parameters = I.params(sig).map(([a, b]) => new vscode.ParameterInformation([a + head.length, b + head.length]));
                h.signatures.push(x);
            }
            h.activeParameter = call.arg;
            const fit = h.signatures.findIndex((s) => s.parameters.length > call.arg);
            h.activeSignature = Math.max(fit, 0);
            return h;
        },
    }, "(", ","));

    // ---------------------------------------------------------------- the hover and the places

    const place = (r) => (r && r.file ? new vscode.Location(vscode.Uri.file(r.file), new vscode.Position(r.line, r.col)) : null);

    on(vscode.languages.registerHoverProvider(hlsl, {
        async provideHover(doc, pos) {
            const range = doc.getWordRangeAtPosition(pos, /[A-Za-z_]\w*/);
            if (!range || inComment(doc.lineAt(pos.line).text.slice(0, pos.character))) return null;
            const word = doc.getText(range);
            const r = await g.ask("cursor", doc, pos);
            const m = new vscode.MarkdownString();
            if (r && r.file) {
                let text = r.decl.replace(/\s+$/, "");
                const lead = /^\s*/.exec(text)[0];
                text = text.split("\n").map((l) => (l.startsWith(lead) ? l.slice(lead.length) : l)).slice(0, 40).join("\n");
                m.appendCodeblock(text, "hlsl");
                if (r.comment) m.appendText(r.comment.trim() + "\n\n");
                const at = vscode.Uri.file(r.file).with({ fragment: `L${r.line + 1}` });
                m.appendMarkdown(`\n\n[${path.basename(r.file)}:${r.line + 1}](${at.toString()})`);
                return new vscode.Hover(m, range);
            }
            const f = I.table.get(word);
            if (f) {
                m.appendCodeblock(f.sigs.map((s) => `${f.type} ${s}`).join("\n"), "hlsl");
                m.appendText(f.doc);
                return new vscode.Hover(m, range);
            }
            if (r && r.type && !/bound member/.test(r.type)) { m.appendCodeblock(`${cleanType(r.type)} ${r.name}`, "hlsl"); return new vscode.Hover(m, range); }
            return null;
        },
    }));

    on(vscode.languages.registerDefinitionProvider(hlsl, {
        async provideDefinition(doc, pos) {
            const inc = INCLUDE.exec(doc.lineAt(pos.line).text);
            if (inc) {
                const p = await g.resolveInclude(doc.uri.fsPath, inc[1]);
                return p ? new vscode.Location(vscode.Uri.file(p), new vscode.Position(0, 0)) : null;
            }
            return place(await g.ask("cursor", doc, pos));
        },
    }));

    on(vscode.languages.registerReferenceProvider(hlsl, {
        async provideReferences(doc, pos) {
            const w = doc.getWordRangeAtPosition(pos);
            return ((await g.ask("references", doc, w ? w.start : pos)) || []).map(place);
        },
    }));

    on(vscode.languages.registerDocumentSymbolProvider(hlsl, {
        async provideDocumentSymbols(doc) {
            const root = await g.contextOf(doc.uri.fsPath);
            if (!root) return null;
            const make = (x) => {
                const at = new vscode.Range(x.at[0], x.at[1], x.at[0], x.at[1] + x.name.length);
                const all = new vscode.Range(...x.range);
                const s = new vscode.DocumentSymbol(x.name, x.kind === 2 || x.kind === 22 ? "" : cleanType(x.type), SYMBOLS[x.kind] || S.Variable, all.contains(at) ? all : at, at);
                s.children = x.children.map(make);
                return s;
            };
            return ((await g.sense.request("symbols", root, doc.uri.fsPath)) || []).map(make);
        },
    }));

    // the colours by the meaning : the grammar of vscode sees only words
    const TYPES = ["namespace", "struct", "class", "enum", "enumMember", "function", "method", "property", "variable", "parameter", "macro", "type", "typeParameter"];
    const TOKENS = { 2: "struct", 4: "class", 5: "enum", 6: "property", 7: "enumMember", 8: "function", 9: "variable", 10: "parameter", 20: "type", 21: "method", 22: "namespace", 27: "typeParameter", 28: "typeParameter", 30: "function", 31: "class", 36: "type", 501: "macro" };
    const BUILTIN = /^(float|int|uint|bool|half|double|dword|min16float|min16u?int|float16_t|float32_t|float64_t|u?int(16|32|64)_t)\d?(x\d)?$/;
    const legend = new vscode.SemanticTokensLegend(TYPES, ["globalScope", "readonly"]);
    on(vscode.languages.registerDocumentSemanticTokensProvider(hlsl, {
        onDidChangeSemanticTokens: g.hintsChanged.event,
        async provideDocumentSemanticTokens(doc, cancel) {
            const root = await g.contextOf(doc.uri.fsPath);
            if (!root || cancel.isCancellationRequested) return null;
            const version = doc.version;
            const r = await g.sense.request("tokens", root, doc.uri.fsPath);
            if (!r || version !== doc.version) return null;
            const b = new vscode.SemanticTokensBuilder(legend);
            // float3 and its like keep the colour of the grammar
            for (const [line, col, size, kind, mods] of r) if (TOKENS[kind] && !(kind === 20 && BUILTIN.test(doc.lineAt(line).text.substr(col, size)))) b.push(line, col, size, TYPES.indexOf(TOKENS[kind]), mods);
            return b.build();
        },
    }, legend));

    on(vscode.languages.registerInlayHintsProvider(hlsl, {
        onDidChangeInlayHints: g.hintsChanged.event,
        async provideInlayHints(doc, range) {
            if (!setting("parameterHints")) return [];
            const root = await g.contextOf(doc.uri.fsPath);
            if (!root) return [];
            const r = (await g.sense.request("hints", root, doc.uri.fsPath, range.start.line, range.end.line)) || [];
            return r.map((h) => new vscode.InlayHint(new vscode.Position(h.line, h.col), h.name + ":", vscode.InlayHintKind.Parameter)).map((h) => { h.paddingRight = true; return h; });
        },
    }));

    on(vscode.languages.registerDocumentLinkProvider(hlsl, {
        async provideDocumentLinks(doc) {
            const r = [];
            for (let i = 0; i < doc.lineCount; i++) {
                const t = doc.lineAt(i).text, m = INCLUDE.exec(t);
                const p = m && (await g.resolveInclude(doc.uri.fsPath, m[1]));
                if (p) r.push(new vscode.DocumentLink(new vscode.Range(i, m[0].length - m[1].length, i, m[0].length), vscode.Uri.file(p)));
            }
            return r;
        },
    }));

    // the fix of an #include : the path that every compiler finds
    on(vscode.languages.registerCodeActionsProvider({ scheme: "file" }, {
        async provideCodeActions(doc, range, ctx) {
            const r = [];
            for (const d of ctx.diagnostics) {
                if (d.source !== "mox-hlsl" || d.code !== "include") continue;
                const m = INCLUDE.exec(doc.lineAt(d.range.start.line).text);
                const p = m && (await g.resolveInclude(doc.uri.fsPath, m[1]));
                if (!p) continue;
                const good = relative(doc.uri.fsPath, p);
                const a = new vscode.CodeAction(`Write the path : ${good}`, vscode.CodeActionKind.QuickFix);
                a.edit = new vscode.WorkspaceEdit();
                a.edit.replace(doc.uri, new vscode.Range(d.range.start.line, m[0].length - m[1].length, d.range.start.line, m[0].length), good);
                a.diagnostics = [d];
                a.isPreferred = true;
                r.push(a);
            }
            return r;
        },
    }, { providedCodeActionKinds: [vscode.CodeActionKind.QuickFix] }));

    for (const d of vscode.workspace.textDocuments) if (isShader(d)) g.check(d, 0);

    // two extensions would show every error twice
    const other = vscode.extensions.getExtension("antaalt.shader-validator");
    if (other && vscode.workspace.getConfiguration("shader-validator").get("hlsl.enabled") !== false && !context.globalState.get("asked")) {
        vscode.window.showInformationMessage("Mox HLSL : Shader Validator also checks HLSL , so every error comes twice .", "Turn off its HLSL", "Keep both").then((a) => {
            if (a) context.globalState.update("asked", true);
            if (a === "Turn off its HLSL") vscode.workspace.getConfiguration("shader-validator").update("hlsl.enabled", false, vscode.ConfigurationTarget.Global);
        });
    }
    return { engine: g };
}

module.exports = { activate, deactivate() {} };
