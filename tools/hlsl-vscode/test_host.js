// the checks inside of a real VS Code , with a profile of their own :
//   code --extensionDevelopmentPath=<this folder> --extensionTestsPath=<this folder>/test_host.js --user-data-dir=<temp> --disable-extensions <MoxEngine>
"use strict";
const vscode = require("vscode");
const fs = require("fs");
const path = require("path");
exports.run = async () => {
    const root = path.resolve(__dirname, "..", "..");
    const out = [];
    let bad = 0;
    const check = (n, ok, more) => { if (!ok) bad++; out.push(`${ok ? "ok  " : "FAIL"} ${n}${more === undefined ? "" : " : " + more}`); };
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    const wait = async (f, ms) => { for (const t = Date.now(); Date.now() - t < ms; await sleep(50)) if (f()) return Date.now() - t; return -1; };
    const errors = (u) => vscode.languages.getDiagnostics(u).filter((d) => d.severity === 0);
    const X = (c, ...a) => vscode.commands.executeCommand(c, ...a);
    try {
        const open = async (f) => { const d = await vscode.workspace.openTextDocument(path.join(root, f)); await vscode.window.showTextDocument(d, { preview: false }); return d; };
        const edit = async (d, r, t) => { const e = new vscode.WorkspaceEdit(); e.replace(d.uri, r, t); await vscode.workspace.applyEdit(e); };
        const find = (d, t) => d.positionAt(d.getText().indexOf(t));
        const d = await open("Shaders/RSP/updatePositions.hlsl");
        const ext = vscode.extensions.getExtension("pe3.mox-hlsl");
        const g = (await ext.activate()).engine;
        const state = () => [...g.states.values()].find((s) => s.root.toLowerCase().endsWith("updatepositions.hlsl"));
        let t = await wait(() => state() && state().full && state().fullVersion === state().version, 20000);
        check("the full compilation ends", t >= 0, `${t} ms , ${errors(d.uri).length} errors`);
        check("no false errors", errors(d.uri).length === 0, errors(d.uri).map((e) => e.message).join(" | "));

        const p = find(d, "if(!features.useLichen)");
        await edit(d, new vscode.Range(p, p), "features.\n    ");
        const at = p.translate(0, 9);
        let t0 = Date.now();
        let r = await X("vscode.executeCompletionItemProvider", d.uri, at, ".");
        const names = (l) => l.items.map((i) => (typeof i.label === "string" ? i.label : i.label.label));
        check("features.", names(r).includes("MUD") && !names(r).includes("lerp"), `${r.items.length} items , ${Date.now() - t0} ms`);
        await edit(d, new vscode.Range(p, p.translate(0, 9)), "features.MU;");
        t = await wait(() => errors(d.uri).some((e) => /no member named 'MU'/.test(e.message)), 5000);
        check("an error while typing", t >= 0, `${t} ms , ${JSON.stringify(errors(d.uri).map((e) => [e.range.start.line, e.message]))}`);
        await edit(d, new vscode.Range(p, p.translate(0, 12)), "features.brandNew;");
        await wait(() => errors(d.uri).some((e) => /brandNew/.test(e.message)), 5000);

        // the header is changed in the editor and not saved : the error of the shader goes away by itself
        const h = await open("include/shaderStructures/shaderStructure.h");
        const i = h.getText().lastIndexOf("    uint32_t cloudsRequired;");
        const q = h.positionAt(i);
        await edit(h, new vscode.Range(q, q), "    uint brandNew;\n");
        t = await wait(() => !errors(d.uri).some((e) => /brandNew/.test(e.message)), 5000);
        check("a header without a reload", t >= 0, `${t} ms`);
        await vscode.window.showTextDocument(h);
        await X("workbench.action.files.revert");
        t = await wait(() => errors(d.uri).some((e) => /brandNew/.test(e.message)), 5000);
        check("the header is reverted , the error is back", t >= 0, `${t} ms`);

        await vscode.window.showTextDocument(d);
        await edit(d, new vscode.Range(p, p.translate(0, 18)), "lerp(1.0f , ");
        let s = await X("vscode.executeSignatureHelpProvider", d.uri, p.translate(0, 12), ",");
        check("the signature of an intrinsic", s && s.activeParameter === 1, s && s.signatures[0].label);
        await edit(d, new vscode.Range(p, p.translate(0, 12)), "offsetRay(1.0f , ");
        s = await X("vscode.executeSignatureHelpProvider", d.uri, p.translate(0, 17), ",");
        check("the overloads", s && s.signatures.length === 2, s && s.signatures.map((x) => x.label).join(" ; "));
        // the call through a namespace , the cursor is inside of float3( in its arguments
        await edit(d, new vscode.Range(p, p.translate(0, 17)), "Lichen::cellOf(float3(1.0f , ");
        const lich = (g.states.size && (await g.sense.request("complete", d.uri.fsPath, d.uri.fsPath, p.line, p.character + 8))).items.find((x) => x.kind === 8);
        await edit(d, new vscode.Range(p, p.translate(0, 29)), `Lichen::${lich.name}(float3(1.0f , `);
        const inner = p.translate(0, `Lichen::${lich.name}(float3(1.0f , `.length);
        s = await X("vscode.executeSignatureHelpProvider", d.uri, inner, ",");
        check("a function of a namespace around float3(", s && s.signatures[0].label.includes(lich.name), s && s.signatures[0].label);
        await edit(d, new vscode.Range(p, inner), "Gro");
        r = await X("vscode.executeCompletionItemProvider", d.uri, p.translate(0, 3));
        check("the global functions", ["GroupMemoryBarrierWithGroupSync", "InterlockedAdd", "lerp", "RAY_FLAG_NONE", "offsetRay", "ResourceDescriptorHeap", "float3"].every((n) => names(r).includes(n)), r.items.length);
        const sv = find(d, ": SV_DispatchThreadID");
        r = await X("vscode.executeCompletionItemProvider", d.uri, sv.translate(0, 2), ":");
        check("the semantics", names(r).includes("SV_GroupThreadID"), r.items.length);
        const v = find(d, "playerPosition - position");
        r = await X("vscode.executeHoverProvider", d.uri, v.translate(0, 3));
        check("the hover", r.length > 0, r.map((x) => x.contents.map((c) => c.value || c).join(" ")).join(" ").replace(/\s+/g, " "));
        r = await X("vscode.executeDefinitionProvider", d.uri, v.translate(0, 3));
        check("the definition", r.length > 0 && /shaderStructure\.h$/.test(r[0].uri.fsPath), r[0] && `${r[0].uri.fsPath}:${r[0].range.start.line + 1}`);
        await X("workbench.action.files.revert");

        const c = await open("include/moxSourceCluster/Lichen.hlsl");
        const k = c.uri.fsPath.replace(/\\/g, "/").toLowerCase();
        t = await wait(() => g.contexts.get(k), 5000);
        check("a header has a shader", t >= 0, g.status.text);
        const cl = await open("include/moxSourceCluster/SceneClouds.hlsl");
        await wait(() => [...g.states.values()].some((x) => /sceneclouds/i.test(x.root) && x.fullVersion === x.version), 8000);
        check("SceneClouds alone", errors(cl.uri).length === 0, errors(cl.uri).map((e) => e.message).join(" | "));
        // RayGen : the fast check has wrong errors there , they have to be hidden , also after an edit
        const ray = await open("Shaders/PathTracing/RayGen.hlsl");
        const rs = () => [...g.states.values()].find((x) => /pathtracing[\\/]raygen/i.test(x.root));
        t = await wait(() => rs() && rs().full && rs().fullVersion === rs().version, 15000);
        const z = new vscode.Position(ray.lineCount - 1, 0);
        await edit(ray, new vscode.Range(z, z), "\n// x\n");
        await sleep(250);
        const all = () => vscode.languages.getDiagnostics().flatMap(([u, l]) => l.filter((x) => x.severity === 0).map((x) => `${path.basename(u.fsPath)}:${x.range.start.line + 1} ${x.message}`));
        check("no false errors in RayGen after an edit", all().length === 0, `${t} ms , ${all().slice(0, 4).join(" | ")}`);
        await X("workbench.action.files.revert");
        // probeRT : a new compilation stops the old one
        const pr = await open("Shaders/RSP/probeRT.hlsl");
        await sleep(1500);
        const e0 = pr.positionAt(pr.getText().length);
        await edit(pr, new vscode.Range(e0, e0), "\nvoid broken(){ undefinedName = 1; }\n");
        t = await wait(() => errors(pr.uri).some((x) => /undefinedName/.test(x.message)), 3000);
        check("an error in probeRT while it compiles", t >= 0, `${t} ms`);
        await X("workbench.action.files.revert");

        // an #include without a folder : the warning and its fix , the file by its name
        const u = await open("Shaders/RSP/updatePositions.hlsl");
        const l0 = u.lineAt(0).text, line = [...Array(u.lineCount).keys()].find((n) => /#include.*ShaderStructure/i.test(u.lineAt(n).text));
        const old = u.lineAt(line).range;
        await edit(u, old, '#include "ShaderStructure.h"');
        const note = () => vscode.languages.getDiagnostics(u.uri).filter((x) => x.source === "mox-hlsl");
        t = await wait(() => note().length > 0, 5000);
        check("an #include without a folder", t >= 0 && errors(u.uri).length === 0, `${t} ms , ${note().map((x) => x.message)} ${errors(u.uri).slice(0, 2).map((x) => x.message)}`);
        r = await X("vscode.executeCodeActionProvider", u.uri, note()[0].range);
        const fix = r.find((x) => /Write the path/.test(x.title));
        check("its fix", !!fix, fix && fix.title);
        await vscode.workspace.applyEdit(fix.edit);
        t = await wait(() => note().length === 0, 5000);
        check("the fix removes the warning", t >= 0 && errors(u.uri).length === 0, u.lineAt(line).text);
        await edit(u, u.lineAt(line).range, '#include "Lic');
        r = await X("vscode.executeCompletionItemProvider", u.uri, new vscode.Position(line, 13), '"');
        const li = r.items.find((x) => /Lichen\.hlsl$/.test(x.insertText || ""));
        check("a file by its name", !!li, li && li.insertText);
        await X("workbench.action.files.revert");
    } catch (e) { bad++; out.push("FAIL " + (e && e.stack)); }
    out.push(bad ? `${bad} FAILED` : "all is ok");
    fs.writeFileSync(process.env.MOX_HLSL_RESULT || path.join(require("os").tmpdir(), "mox-hlsl-test.txt"), out.join("\n") + "\n");
    if (bad) throw new Error("failed");
};
