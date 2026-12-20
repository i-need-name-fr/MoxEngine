// the process of mox-hlsl-server , and what is known about the engine ( the include folders , the flags of DXC ) . nothing of vscode here : test.js uses it too
"use strict";
const cp = require("child_process");
const fs = require("fs");
const path = require("path");

const SERVER = path.join(__dirname, "bin", "mox-hlsl-server.exe");

class Server {
    constructor(dll, log) {
        this.dll = dll;
        this.log = log || (() => {});
        this.next = 1;
        this.waiting = new Map();
        this.state = [];            // the config and the overlays : a restarted process gets them again
        this.overlays = new Map();
        this.crashes = 0;
        this.process = null;
        this.disposed = false;
    }

    start() {
        const p = cp.spawn(SERVER, [this.dll], { stdio: ["pipe", "pipe", "pipe"], windowsHide: true });
        this.process = p;
        let rest = [];
        p.stdout.on("data", (d) => {
            let at = 0;
            for (let i = d.indexOf(10); i >= 0; i = d.indexOf(10, at)) {
                rest.push(d.subarray(at, i));
                at = i + 1;
                const line = Buffer.concat(rest).toString("utf8");
                rest = [];
                let a;
                try { a = JSON.parse(line); } catch (e) { this.log("bad answer : " + e.message); continue; }
                const w = this.waiting.get(a.id);
                this.waiting.delete(a.id);
                if (w) w(a.result);
            }
            if (at < d.length) rest.push(Buffer.from(d.subarray(at)));
        });
        p.stderr.on("data", (d) => this.log(String(d).trim()));
        p.stdin.on("error", () => {});
        p.on("error", (e) => { this.log("server : " + e.message); if (this.process === p) this.process = null; this.failAll(); });
        p.on("exit", (code) => {
            if (this.process !== p) return;
            this.process = null;
            this.failAll();
            if (!this.disposed) { this.crashes++; this.log("server exited , code " + code); }
        });
        if (this.config) this.write("config", this.config);
        for (const [file, text] of this.overlays) this.write("overlay", [file, text]);
    }

    failAll() {
        const w = [...this.waiting.values()];
        this.waiting.clear();
        for (const f of w) f(null);
    }

    write(cmd, fields) {
        const id = this.next++;
        const parts = [Buffer.from(`${id} ${cmd} ${fields.length}\n`)];
        for (const f of fields) {
            const b = Buffer.from(String(f), "utf8");
            parts.push(Buffer.from(b.length + "\n"), b);
        }
        this.process.stdin.write(Buffer.concat(parts));
        return id;
    }

    // null : the server has died on this request or can not start
    request(cmd, ...fields) {
        if (this.disposed) return Promise.resolve(null);
        if (!this.process) {
            if (this.crashes > 20) return Promise.resolve(null);
            this.start();
        }
        return new Promise((ok) => this.waiting.set(this.write(cmd, fields), ok));
    }

    configure(includeDirs, senseArgs, standaloneHeader, project) {
        this.config = [includeDirs.join("\n"), senseArgs.join("\n"), standaloneHeader || "", project || ""];
        return this.request("config", ...this.config);
    }

    overlay(file, text) { this.overlays.set(file, text); return this.request("overlay", file, text); }
    close(file) { this.overlays.delete(file); return this.request("close", file); }

    // a long compilation that nobody needs any more
    kill() {
        const p = this.process;
        this.process = null;
        this.failAll();
        if (p) p.kill();
    }

    dispose() { this.disposed = true; this.kill(); }
}

const DEFAULT_FLAGS = [
    "-spirv", "-T", "lib_6_7", "-HV", "202x", "-fspv-target-env=vulkan1.3",
    "-fspv-extension=SPV_EXT_descriptor_indexing", "-fspv-extension=SPV_KHR_ray_tracing", "-fspv-extension=SPV_KHR_ray_query",
    "-fspv-extension=SPV_EXT_mesh_shader", "-fspv-extension=SPV_KHR_physical_storage_buffer", "-enable-16bit-types",
];

const exists = (p) => { try { fs.accessSync(p); return true; } catch { return false; } };

// the project of a file : the engine , else the nearest folder of a repository or of a build system , else the open folder , else the folder of the file
const MARKS = [".git", "CMakeLists.txt", "premake5.lua", "xmake.lua", "Cargo.toml", "meson.build", ".vscode"];
function projectRoot(file, open) {
    const engine = engineRoot(file);
    if (engine && engineFlags(engine)) return engine;
    for (let d = path.dirname(file); path.dirname(d) !== d; d = path.dirname(d)) {
        if (MARKS.some((m) => exists(path.join(d, m)))) return d;
        // a .sln or a .vcxproj has any name
        try { if (fs.readdirSync(d).some((f) => /\.(sln|vcxproj|uproject)$/i.test(f))) return d; } catch { break; }
        if (open && path.relative(open, d) === "") return d;
    }
    return engine || path.dirname(file);
}

// the include folders : of the flags of the engine , else the usual ones of the project
function includeFolders(root, isEngine) {
    const r = isEngine ? engineIncludes(root) : [];
    for (const n of isEngine ? [] : ["include", "inc", "shaders", "src"]) r.push(path.join(root, n));
    if (!r.length) r.push(path.join(root, "include"));
    return r.filter((d, i) => exists(d) && r.findIndex((x) => x.toLowerCase() === d.toLowerCase()) === i);
}

// the nearest folder above the file that has include/ : the root of the engine
function engineRoot(file) {
    for (let d = path.dirname(file); ; d = path.dirname(d)) {
        if (path.basename(d).toLowerCase() !== "include" && exists(path.join(d, "include"))) return d;
        if (path.dirname(d) === d) return null;
    }
}

// the flags that the engine itself gives to DXC : read from DXCManager.hpp , so the editor and the engine can not disagree
function managerFlags(root) {
    if (!root) return null;
    let text;
    try { text = fs.readFileSync(path.join(root, "include", "DXC", "DXCManager.hpp"), "utf8"); } catch { return null; }
    const at = text.indexOf('L"-spirv"');
    if (at < 0) return null;
    const a = text.lastIndexOf("{", at), b = text.indexOf("}", at);
    const body = text.slice(a, b).replace(/\/\/.*$/gm, "");
    return [...body.matchAll(/L"((?:[^"\\]|\\.)*)"/g)].map((m) => m[1]);
}

function engineFlags(root) {
    const flags = managerFlags(root);
    if (!flags) return null;
    const r = [];
    for (let i = 0; i < flags.length; i++) {
        if (flags[i] === "-I") { i++; continue; }       // the includes are expanded by the server
        r.push(flags[i]);
    }
    return r.includes("-T") ? r : null;
}

// -I "../include/" is relative to the folder that the engine is started from : build/
function engineIncludes(root) {
    const flags = managerFlags(root) || [], r = [];
    for (let i = 0; i < flags.length; i++) if (flags[i] === "-I" && flags[i + 1]) r.push(path.resolve(root, "build", flags[++i]));
    return r;
}

// the flags that the IntelliSense of DXC understands
function senseFlags(flags) {
    const r = ["-D", "__spirv__=1"];
    for (let i = 0; i < flags.length; i++) {
        if (flags[i] === "-HV" || flags[i] === "-D") { r.push(flags[i], flags[i + 1]); i++; }
        else if (flags[i].startsWith("-D") || flags[i] === "-enable-16bit-types") r.push(flags[i]);
    }
    // the newest library profile : the completion knows SER ( dx::HitObject ) , and the real compiler says if the profile of the engine is too old for it
    r.push("-T", "lib_6_9");
    return r;
}

function findCompiler(setting) {
    const list = [setting];
    if (process.env.VULKAN_SDK) list.push(path.join(process.env.VULKAN_SDK, "Bin", "dxcompiler.dll"));
    try {
        const v = fs.readdirSync("C:/VulkanSDK").sort((a, b) => b.localeCompare(a, undefined, { numeric: true }));
        for (const d of v) list.push(path.join("C:/VulkanSDK", d, "Bin", "dxcompiler.dll"));
    } catch { /* no SDK there */ }
    for (const p of list) {
        if (!p) continue;
        const f = p.toLowerCase().endsWith(".dll") ? p : path.join(path.dirname(p), "dxcompiler.dll");
        if (exists(f)) return f;
    }
    return null;
}

module.exports = { Server, DEFAULT_FLAGS, SERVER, projectRoot, includeFolders, engineRoot, engineFlags, senseFlags, findCompiler, exists };
