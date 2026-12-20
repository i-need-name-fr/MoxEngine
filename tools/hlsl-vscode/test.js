// the checks on the real shaders of the engine , without vscode :
//   $env:ELECTRON_RUN_AS_NODE = 1 ; & "<VS Code>\Code.exe" test.js          ( or node test.js )
//   ... test.js all     also compiles every shader and compares it with the fast check
"use strict";
const fs = require("fs");
const path = require("path");
const c = require("./client");

const root = path.resolve(__dirname, "..", "..").replace(/\\/g, "/");
const S = (f) => `${root}/Shaders/${f}.hlsl`;
const I = (f) => `${root}/include/${f}`;
let bad = 0;
const check = (name, ok, more) => { if (!ok) bad++; console.log(`${ok ? "ok  " : "FAIL"} ${name}${more !== undefined ? " : " + more : ""}`); };

(async () => {
    const dll = c.findCompiler();
    const flags = c.engineFlags(root);
    check("the flags of the engine", flags && flags.includes("-spirv") && !flags.includes("-I"), flags && flags.join(" "));
    const s = new c.Server(dll, (m) => console.log("log", m));
    const start = () => s.configure([`${root}/include`], c.senseFlags(flags), I("shaderStructures/shaderStructure.h"), root);
    await start();

    const read = (f) => fs.readFileSync(f, "utf8");
    // puts a line at the start of the body of the last function that matches , asks at its end
    const at = async (shader, file, before, line, marker) => {
        const text = read(file);
        const lines = text.split(/\r?\n/);
        let i = lines.length - 1;
        while (i >= 0 && !lines[i].includes(before)) i--;
        while (!lines[i].includes("{")) i++;
        lines.splice(i + 1, 0, line);
        await s.overlay(file, lines.join("\n"));
        const head = (marker === undefined ? line : line.slice(0, line.indexOf(marker) + marker.length)).split("\n");
        return [shader, file, i + head.length, head[head.length - 1].length];
    };
    const names = async (shader, file, before, line, marker) => {
        const q = await at(shader, file, before, line, marker);
        const t = Date.now();
        const r = await s.request("complete", ...q);
        await s.close(file);
        const n = new Set((r ? r.items : []).map((x) => x.name));
        n.ms = Date.now() - t;
        return n;
    };
    const member = async (name, shader, file, before, line, want, marker) => {
        const n = await names(shader, file, before, line, marker);
        const lost = want.filter((x) => !n.has(x));
        check(name, lost.length === 0, `${n.size} names , ${n.ms} ms${lost.length ? " , no " + lost.join(" ") + " , has " + [...n].slice(0, 8).join(" ") : ""}`);
    };

    const ray = S("PathTracing/RayGen"), main = '[shader("raygeneration")]';
    await member("features.MUD", ray, ray, main, "    features.", ["MUD", "roughnessScale", "useLichen"]);
    await member("features. inside of an if", ray, ray, main, "    if(features.useLichen && features.) return;", ["MUD"], "&& features.");
    await member("features. in a call over lines", ray, ray, main, "    const float q = max(1.0f , \n        min(features.MU", ["MUD"], "features.MU");
    await member("generalBuffer.", ray, ray, main, "    generalBuffer.", ["playerPosition", "frameIndex"]);
    await member("a swizzle", ray, ray, main, "    float3 vv = 0.0f; vv.", ["x", "xyz", "rgb"]);
    await member("a swizzle of an image", ray, ray, main, "    float qq = positionImage[uint2(0 , 0)].", ["x", "xyz", "w"]);
    await member("a swizzle of a field", ray, ray, main, "    float qq = generalBuffer.playerPosition.", ["x", "xyz"]);
    await member("an image", ray, ray, main, "    positionImage.", ["GetDimensions", "Load"]);
    await member("an element of a buffer", ray, ray, main, "    lightBuffer[0].", ["position", "diffuse"]);
    await member("a texture", ray, ray, main, "    textureHub[0].", ["SampleLevel", "Load", "Gather"]);
    await member("RayQuery", ray, ray, main, "    RayQuery<RAY_FLAG_FORCE_OPAQUE> q; q.", ["Proceed", "TraceRayInline", "CommittedRayT"]);
    await member("RAY_FLAG", ray, ray, main, "    uint f = RAY_", ["RAY_FLAG_NONE", "RAY_FLAG_FORCE_OPAQUE", "RAY_FLAG_SKIP_CLOSEST_HIT_SHADER"], "= ");
    await member("SER dx::", ray, ray, main, "    dx::", ["HitObject", "MaybeReorderThread"]);
    await member("SER dx::HitObject::", ray, ray, main, "    dx::HitObject::", ["TraceRay", "FromRayQuery", "Invoke", "MakeMiss"]);
    await member("a namespace", ray, ray, main, "    lg::", ["LightSource", "MAX_LIGHT_PER_CELL"]);
    await member("the global names", ray, ray, main, "    float q = ", ["features", "offsetRay", "positionImage", "NON_VALID_SLOT"]);
    await member("inside of a header", ray, I("moxSourceCluster/LightHub.hlsl"), "findLightIndices(", "    lightBuffer[0].", ["position", "diffuse"]);
    await member("features. inside of a header", S("RSP/updatePositions"), I("moxSourceCluster/IndirectPixels.hlsl"), "uint2 prevDirectPixelOf(", "    generalBuffer.", ["playerPosition"]);

    // SceneClouds is not included by any shader yet , it is checked alone
    const clouds = I("moxSourceCluster/SceneClouds.hlsl");
    let live = await s.request("live", clouds);
    check("a set without a shader", live && live.files.some((f) => f.endsWith("shaderStructure.h")) && !live.diags.length, JSON.stringify(live && live.diags));
    const full = await s.request("compile", clouds, flags.join("\n"));
    check("its real compilation", full && full.ok, JSON.stringify(full && full.diags));

    // an unsaved header
    const header = I("shaderStructures/shaderStructure.h");
    const upd = S("RSP/updatePositions");
    await s.overlay(upd, read(upd).replace("features.useLichen", "features.brandNew"));
    const errors = async (r) => (await s.request("live", r)).diags.filter((d) => d.message.includes("brandNew"));
    let e = await errors(upd);
    check("an unknown field is an error", e.length === 1 && e[0].file.toLowerCase() === upd.toLowerCase(), JSON.stringify(e[0]));
    const h = read(header);
    const k = h.lastIndexOf("    uint32_t cloudsRequired;");
    await s.overlay(header, h.slice(0, k) + "    uint brandNew;\n" + h.slice(k));
    e = await errors(upd);
    check("the unsaved header is seen without a reload", e.length === 0, JSON.stringify(e));
    await s.close(header); await s.close(upd);

    const cursor = async (shader, text) => {
        const lines = read(shader).split(/\r?\n/);
        const i = lines.findIndex((l) => l.includes(text));
        return s.request("cursor", shader, shader, i, lines[i].indexOf(text) + text.length - 1);
    };
    const f = await cursor(ray, "1000.0f , features.sunShadowFade");
    check("hover on a field", f && f.name === "sunShadowFade" && f.file.endsWith("include/shaderStructures/shaderStructure.h"), JSON.stringify(f));
    const g = await cursor(ray, "= calculateSunShadow");
    check("hover on a function", g && g.name === "calculateSunShadow" && /RayGen/.test(g.file), JSON.stringify(g));
    const m = await cursor(S("DeferredRender/fragmentShader"), "!= NON_VALID_SLOT");
    check("hover on a macro", m && m.macro, JSON.stringify(m));

    let q = await at(ray, ray, main, "    float3 o = ");
    let sig = await s.request("signatures", ...q, "offsetRay");
    check("the overloads of a function", sig && sig.length === 2, JSON.stringify(sig));
    q = await at(ray, ray, main, "    RayQuery<RAY_FLAG_NONE> q; q.");
    sig = await s.request("signatures", ...q, "TraceRayInline");
    check("the signature of a method", sig && sig.length >= 1, JSON.stringify(sig));
    await s.close(ray);

    for (const f2 of [ray, S("RSP/probeRT"), header, I("moxSourceCluster/LightHub.hlsl")]) {
        const t0 = Date.now();
        const tk = await s.request("tokens", f2 === header || f2.includes("LightHub") ? ray : f2, f2);
        const text = read(f2).split(/\r?\n/);
        const by = {};
        for (const [l, k, n, kind] of tk || []) (by[kind] = by[kind] || new Set()).add(text[l].substr(k, n));
        check(`the colours of ${path.basename(f2)}`, tk && tk.length > 20, `${tk.length} names , ${Date.now() - t0} ms , ${Object.entries(by).map(([k, v]) => k + ": " + [...v].slice(0, 4).join(" ")).join(" ; ")}`);
    }
    const sym = await s.request("symbols", ray, ray);
    check("the symbols", sig && sym.some((x) => x.name === "calculateSunShadow"), sym.length);
    live = await s.request("live", ray);
    check("the inactive regions", live.skipped.length > 0, live.skipped.length);
    const inc = await s.request("includers", I("moxSourceCluster/Lichen.hlsl"), `${root}/Shaders\n${root}/include`);
    check("the shaders of a header", inc.length >= 5, inc.length);
    const hi = await s.request("hints", ray, ray, 700, 1000);
    check("the names of the parameters", hi && hi.length > 0, `${hi && hi.length} , ${JSON.stringify(hi && hi[0])}`);
    const heap = `${root}/Shaders/__heap_test.hlsl`;
    await s.overlay(heap, '[shader("compute")][numthreads(8 , 8 , 1)]\nvoid main(uint3 id : SV_DispatchThreadID){\n    RWTexture2D<float4> t = ResourceDescriptorHeap[3];\n    t[id.xy] = 1.0f;\n}\n');
    let r = await s.request("compile", heap, flags.join("\n"));
    check("ResourceDescriptorHeap compiles", r.ok, JSON.stringify(r.diags));
    r = await s.request("live", heap);
    check("ResourceDescriptorHeap in the fast check", r.diags.length === 0, JSON.stringify(r.diags));
    console.log("info -fspv-use-descriptor-heap is", (await s.request("knows", "-fspv-use-descriptor-heap")) ? "known" : "unknown", "to this DXC");
    await s.overlay(heap, "RaytracingAccelerationStructure tlas;\nstruct [raypayload] P{ float3 c : read(caller) : write(caller); };\n[shader(\"raygeneration\")]\nvoid main(){\n    RayDesc ray = (RayDesc)0; P load = (P)0;\n    dx::HitObject hit = dx::HitObject::TraceRay(tlas , RAY_FLAG_NONE , 0xFF , 0 , 0 , 0 , ray , load);\n    dx::MaybeReorderThread(hit);\n    dx::HitObject::Invoke(hit , load);\n}\n");
    for (const lib of ["lib_6_7", "lib_6_9"]) {
        r = await s.request("compile", heap, flags.map((x) => (x === "lib_6_7" ? lib : x)).join("\n"));
        console.log("info SER with", lib, r.ok ? "compiles" : r.diags.filter((d) => d.severity > 2).slice(0, 2).map((d) => d.message).join(" | "));
    }
    await s.close(heap);

    // a project of its own , nothing of the engine : the files are found without a folder
    const os = require("os");
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "mox-hlsl-")).replace(/\\/g, "/");
    const put = (f, t) => { fs.mkdirSync(path.dirname(`${tmp}/${f}`), { recursive: true }); fs.writeFileSync(`${tmp}/${f}`, t); return `${tmp}/${f}`; };
    put("CMakeLists.txt", "");
    const deep = put("app/render/passes/blur/blur.hlsl", '#include "Common.hlsl"\n#include "noise.hlsli"\n#include "lib/brdf.hlsl"\n#ifdef NEVER\n#include "nowhere.hlsl"\n#endif\nRWTexture2D<float4> image;\n[numthreads(8 , 8 , 1)]\nvoid main(uint3 id : SV_DispatchThreadID){ Light l = (Light)0; image[id.xy] = float4(l.color * noise(1.0f) * brdf() , 1.0f); }\n');
    put("app/render/include/Common.hlsl", "#pragma once\nstruct Light{ float3 color; };\n");
    put("app/shared/deep/down/noise.hlsli", '#pragma once\n#include "Common.hlsl"\nfloat noise(float x){ return frac(sin(x)); }\n');
    put("third/lib/brdf.hlsl", "#pragma once\nfloat brdf(){ return 1.0f; }\n");
    put("other/Common.hlsl", "#pragma once\n#error the wrong Common\n");
    put("build/lib/brdf.hlsl", "#error the copy of the build\n");
    check("the root of another project", path.relative(c.projectRoot(deep), tmp) === "", c.projectRoot(deep));
    check("the root of the engine", path.relative(c.projectRoot(ray), root) === "", c.projectRoot(ray));
    check("the include folders of the engine", c.includeFolders(root, true).length === 1, c.includeFolders(root, true).join(" "));
    const p2 = new c.Server(dll, (m) => console.log("log", m));
    await p2.configure(c.includeFolders(tmp, false), c.senseFlags(c.DEFAULT_FLAGS), "", tmp);
    let o = await p2.request("live", deep);
    check("the files without a folder", o.diags.length === 0 && o.files.length === 4, JSON.stringify([o.diags, o.far.map((x) => `${x.name} -> ${path.relative(tmp, x.path)}`)]));
    o = await p2.request("compile", deep, c.DEFAULT_FLAGS.join("\n"));
    check("they compile , [numthreads] without [shader]", o.ok && !o.diags.length, JSON.stringify(o.diags));
    o = await p2.request("includers", `${tmp}/app/render/include/Common.hlsl`, tmp);
    check("the shader of a header of that project", o.length === 1 && /blur/.test(o[0]), JSON.stringify(o));
    put("app/render/passes/blur/Common.hlsl", "#pragma once\nstruct Light{ float3 color; float near; };\n");
    o = await p2.request("live", deep);
    check("the folder of the file is the first", o.files.some((x) => /blur\/Common/.test(x)), o.files.length);
    const many = put("app/broken.hlsl", '#include "absent.hlsl"\nvoid f(){}\n');
    o = await p2.request("live", many);
    check("what is nowhere is an error", o.diags.length === 1 && o.diags[0].line === 0, JSON.stringify(o.diags));
    p2.dispose();
    fs.rmSync(tmp, { recursive: true, force: true });
    live = await s.request("live", ray);
    check("the engine itself needs no search", live.far.filter((x) => !live.skipped.some((k) => k.file === x.file && x.line >= k.start && x.line <= k.end)).length === 0, JSON.stringify(live.far.slice(0, 2)));

    // templates , a set of overloads , every function of the table
    const tpl = `${root}/Shaders/__template_test.hlsl`;
    const body = 'template<typename T , uint N> struct Ring{ T items[N]; uint head; T last(){ return items[head]; } };\ntemplate<typename T> T blend(T a , T b , float t){ return lerp(a , b , t); }\nstruct Probe{ float3 light; uint age; };\nfloat pick(float a){ return a; }\nfloat2 pick(float2 a , uint b){ return a; }\ngroupshared uint counter;\n[shader("compute")][numthreads(8 , 8 , 1)]\nvoid main(uint3 id : SV_DispatchThreadID){\n    Ring<Probe , 4> ring;\n    HERE\n}\n';
    const tplAsk = async (line, cmd, ...more) => {
        await s.overlay(tpl, body.replace("HERE", line));
        return s.request(cmd, tpl, tpl, 9, 4 + line.length, ...more);
    };
    const has = (x, ...w) => { const n = new Set(x.items.map((y) => y.name)); return w.every((y) => n.has(y)); };
    r = await tplAsk("ring.", "complete");
    check("the members of a template", has(r, "items", "head", "last"), JSON.stringify(r.items.map((x) => `${x.type} ${x.sig}`)));
    r = await tplAsk("ring.last().", "complete");
    check("the type that a template gives", has(r, "light", "age"), r.items.map((x) => x.name).join(" "));
    r = await tplAsk("ring.items[0].light.", "complete");
    check("a chain through a template", has(r, "x", "xyz"), r.items.length);
    r = await tplAsk("", "signatures", "blend");
    check("a template function", r.length === 1, JSON.stringify(r));
    r = await tplAsk("", "signatures", "pick");
    check("two overloads", r.length === 2, JSON.stringify(r.map((x) => `${x.type} ${x.sig}`)));
    const I2 = require("./intrinsics");
    // the table of the intrinsics is inside of the dll as plain names
    const bytes = fs.readFileSync(dll).toString("latin1");
    const unknown = [...I2.table.keys()].filter((n) => !bytes.includes("\0" + n + "\0"));
    check("every function of the table is known to DXC", unknown.length === 0, `${I2.table.size} , unknown : ${unknown.join(" ")}`);
    r = await tplAsk("const Ring<Probe , 4> fixed = ring; fixed.", "complete");
    check("the methods of a const object", has(r, "last", "head"), r.items.map((x) => x.name).join(" "));
    r = await s.request("declared", ray, "calculateSunShadow");
    check("out and inout of the source", r.length === 2 && r.every((x) => x.included) && /, out float rawShadow/.test(r[1].sig), JSON.stringify(r));
    r = await s.request("declared", clouds, "findLightIndices");
    check("a function of a file that is not included", r.length >= 1 && !r[0].included, JSON.stringify(r.map((x) => x.sig)));
    const badSem = [];
    for (const x of ["SV_DispatchThreadID", "SV_GroupID", "SV_GroupThreadID", "SV_GroupIndex"]) {
        await s.overlay(tpl, `[shader("compute")][numthreads(8 , 8 , 1)]\nvoid main(${x === "SV_GroupIndex" ? "uint" : "uint3"} a : ${x}){}\n`);
        if (!(await s.request("compile", tpl, flags.join("\n"))).ok) badSem.push(x);
    }
    check("the compute semantics", !badSem.length, badSem.join(" "));
    await s.close(tpl);

    if (process.argv[2] === "all") {
        const list = fs.readdirSync(`${root}/Shaders`, { recursive: true }).map(String).filter((x) => x.endsWith(".hlsl")).map((x) => `${root}/Shaders/${x.replace(/\\/g, "/")}`);
        const jobs = list.slice();
        const result = [];
        await Promise.all(Array.from({ length: 6 }, async () => {
            const w = new c.Server(dll, (x) => console.log("log", x));
            await w.configure(...[[`${root}/include`], c.senseFlags(flags), header, root]);
            for (let x; (x = jobs.shift());) {
                const t0 = Date.now();
                const l = await w.request("live", x);
                const t1 = Date.now();
                const z = await w.request("compile", x, flags.join("\n"));
                result.push({ x, live: l && l.diags.length, liveMs: t1 - t0, ok: z && z.ok, ms: Date.now() - t1, first: l && l.diags.slice(0, 1).map((d) => d.message), diags: z && z.diags });
            }
            w.dispose();
        }));
        const okay = result.filter((x) => x.ok);
        console.log(`${okay.length} of ${list.length} compile , the fast check : max ${Math.max(...result.map((x) => x.liveMs))} ms`);
        for (const x of result.filter((y) => !y.ok)) console.log("no  ", path.relative(root, x.x), x.diags ? x.diags.filter((d) => d.severity > 2).slice(0, 2).map((d) => `${path.basename(d.file)}:${d.line + 1} ${d.message}`).join(" | ") : "the server died");
        const wrong = new Map();
        for (const x of okay) if (x.live) wrong.set(x.first[0], (wrong.get(x.first[0]) || 0) + 1);
        console.log("errors of the fast check in good shaders ( hidden by the extension ) :", [...wrong]);
        const warn = new Map();
        for (const x of okay) for (const d of x.diags) warn.set(d.message, (warn.get(d.message) || 0) + 1);
        console.log("warnings :", [...warn].sort((a, b) => b[1] - a[1]).slice(0, 8));
    }
    s.dispose();
    console.log(bad ? `${bad} FAILED` : "all is ok");
    process.exit(bad ? 1 : 0);
})();
